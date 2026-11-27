"""Export threshold sweeps and a Chinese summary from OD view-experiment outputs."""

import argparse
import csv
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def summary_row(name, model, gate, *, view="in_view", group="all"):
    metrics = model["metrics"][view]["0.5"][gate][group]
    precision, recall, f1 = (pct(metrics[key]) for key in ("precision", "recall", "f1"))
    error = metrics["mean_center_error_m"]
    distance = f"{error:.3f}" if error is not None else "—"
    return f"| {name} | {gate} | {metrics['tp']:,} | {metrics['fp']:,} | {metrics['fn']:,} | {precision} | {recall} | {f1} | {distance} |"


def write_csv(path, models):
    fields = ["model", "view", "score_threshold", "center_gate_m", "ego_range_m",
              "tp", "fp", "fn", "precision", "recall", "f1", "mean_center_error_m"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for name, data in models:
            for view, thresholds in data["metrics"].items():
                for threshold, gates in thresholds.items():
                    for gate, groups in gates.items():
                        for group, scores in groups.items():
                            writer.writerow(dict(model=name, view=view, score_threshold=threshold,
                                                 center_gate_m=gate, ego_range_m=group, **scores))


def write_iou(run, prediction_sources, models):
    from navsim.agents.meanfuser.od_fov_metrics import matched_bev_iou
    from prepare_od_fov_index import CALIBRATION, CONFIG
    from run_od_fov_experiment import read_index
    import numpy as np

    index = read_index(run / "index/val.npz")
    calibration = tuple(index[key] for key in CALIBRATION)
    result = {}
    for source, (name, model) in zip(prediction_sources, models):
        predictions = read_index(run / f"{source}.npz")
        np.testing.assert_array_equal(predictions["tokens"], index["tokens"])
        by_gate = matched_bev_iou(predictions["boxes"], predictions["scores"], index["boxes"],
                                  index["in_view"], calibration, CONFIG.bev_bounds)
        for gate, entry in by_gate.items():
            if entry["pairs"] != model["metrics"]["in_view"]["0.5"][gate]["all"]["tp"]:
                raise ValueError(f"Mismatched IoU pairs for {name} at {gate} m")
        result[name] = by_gate
    (run / ("matched_iou.json" if len(models) > 1 else "joint_matched_iou.json")).write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8",
    )
    return result


def figures(lines, run, folder, heading):
    path = run / folder / "scenes.json"
    if not path.is_file():
        return
    lines.extend(("", heading, ""))
    translations = {"straight": "直路", "junction": "路口", "side_edge": "侧方裁剪边缘"}
    for scene, detail in read_json(path).items():
        image = Path(folder) / detail["figure"]
        if not (run / image).is_file():
            raise FileNotFoundError(image)
        label = translations[scene]
        lines.extend((f"**{label}** · GT 视野内 {detail['gt_in_view']}，总计 {detail['gt_total']}", "",
                      f"![{label}]({image.as_posix()})", ""))


def make_report(run, *, comparison):
    old = read_json(run / "joint_laplace_validation.json")
    models = [("旧联合 Laplace", old)]
    prediction_sources = ["joint_laplace_validation"]
    if comparison:
        new = read_json(run / "deterministic_validation.json")
        keys = ("frames", "gt_in_view", "gt_total")
        if any(old[key] != new[key] for key in keys):
            raise ValueError("Old and new evaluations use different target sets")
        models.append(("新确定性 OD-only", new))
        prediction_sources.append("deterministic_validation")

    out_csv = "threshold_sweep.csv" if comparison else "joint_threshold_sweep.csv"
    write_csv(run / out_csv, models)
    iou = write_iou(run, prediction_sources, models)
    outside = old["gt_total"] - old["gt_in_view"]
    lines = [
        "# MeanFuser 前向相机视野 OD 对照" if comparison else "# MeanFuser 旧联合模型前向相机视野诊断",
        "",
        f"模型选择和数值对照使用上一轮 NAVSIM navtrain 的固定 val_logs，{old['frames']:,} 帧，"
        f"现有 OD 槽中的车辆 GT 共 {old['gt_total']:,} 个，视野内 {old['gt_in_view']:,} 个，"
        f"视野外 {outside:,} 个（{pct(outside / old['gt_total'])}）。这里的车辆数量按帧累计。",
        "",
        "## 统一视野与评估口径", "",
        "- 当前帧使用 CAM_L0、CAM_F0、CAM_R0。原始图像上下各裁 28 px，L0 和 R0 再左右各裁 416 px。"
        "将标注与预测的 BEV 框中心提升到同一 z = 0.5 m 平面，用各帧外参、内参及 OpenCV 畸变投影。"
        "深度为正且中心落在任一保留图像矩形时判为视野内，再与 x、y ∈ [−32, 32] m 的 BEV 取交。"
        "车辆跨边缘时按中心判定。固定高度是为 2D OD 框统一定义的近似，遮挡另属物理可见性问题。",
        "- 同一场景内按分数和视野筛选候选。对 1 m 与 2 m 门槛分别限制可配对的中心距离，"
        "先最大化一对一配对数量，再最小化配对距离总和。视野外预测从主表忽略，单独列作诊断。"
        "距离组以自车到框中心的平面距离定义。TP 和 FN 按 GT 距离归组，FP 按预测距离归组。",
        f"- [完整阈值扫描 CSV]({out_csv}) 使用 0、0.05、0.1、0.2、0.3、0.4、0.5、0.6、0.7、0.8、0.9、0.95、0.99，"
        "含视野内外及 0–10、10–20、20 m 以上各组的 TP、FP、FN、precision、recall 和匹配中心误差。"
        "CSV 中空值表示相应指标无分母。",
        "",
        "## 视野内结果 · 存在性阈值 0.5", "",
        "| 模型 | 门槛（m） | TP | FP | FN | Precision | Recall | F1 | 匹配中心误差（m） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    check_path = run / "index_verification.json"
    if check_path.is_file():
        check = read_json(check_path)
        heading = lines.index("## 视野内结果 · 存在性阈值 0.5")
        lines[heading:heading] = [
            f"抽查 {check['frames']} 帧的车辆槽与旧缓存逐元素一致。{check['gt']} 个车辆中心中，"
            f"固定 z 与标注实际 z 的视野判定有 {check['different_view_assignments']} 个不同。"
            "[抽查记录](index_verification.json)",
            "",
        ]
    for name, model in models:
        lines.extend(summary_row(name, model, gate) for gate in ("1.0", "2.0"))
    lines.extend(("", "以下是上表 TP 配对的平均旋转 BEV IoU，用 Shapely 计算有向矩形的精确多边形交并比。", "",
                  "| 模型 | 1 m 中心门槛 | 2 m 中心门槛 |", "| --- | ---: | ---: |"))
    for name, by_gate in iou.items():
        lines.append(f"| {name} | {pct(by_gate['1.0']['mean_iou'])} | {pct(by_gate['2.0']['mean_iou'])} |")
    lines.extend(("", "### 2 m 门槛下的距离与视野分组", "",
                  "| 模型与分组 | 门槛（m） | TP | FP | FN | Precision | Recall | F1 | 匹配中心误差（m） |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"))
    for name, model in models:
        for group in ("[0,10)", "[10,20)", "[20,+inf)"):
            lines.append(summary_row(f"{name}，视野内 {group} m", model, "2.0", group=group))
        lines.append(summary_row(f"{name}，视野外", model, "2.0", view="out_of_view"))
    lines.extend(("", "### 扫描中 F1 最高的存在性阈值", "",
                  "| 模型 | 门槛（m） | 阈值 | F1 | Precision | Recall |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"))
    for name, model in models:
        for gate in ("1.0", "2.0"):
            scan = {threshold: gates[gate]["all"] for threshold, gates in model["metrics"]["in_view"].items()}
            best_threshold, score = max(scan.items(), key=lambda item: item[1]["f1"] or 0)
            lines.append(f"| {name} | {gate} | {best_threshold} | {pct(score['f1'])} | "
                         f"{pct(score['precision'])} | {pct(score['recall'])} |")
    lines.extend(("", "该表用于查看分数筛选的影响，模型选择和主对照固定阈值 0.5。"))
    lines.extend(("", "## 漏检分解 · 同一组视野内 GT", "",
                  "| 模型 | 门槛（m） | 阈值 0 的 TP | 阈值 0.5 的 TP | 阈值筛掉的配对 | 全部 query 仍未配对 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"))
    for name, model in models:
        for gate in ("1.0", "2.0"):
            no_cut = model["metrics"]["in_view"]["0.0"][gate]["all"]
            cut = model["metrics"]["in_view"]["0.5"][gate]["all"]
            lost = no_cut["tp"] - cut["tp"]
            if lost < 0 or lost + no_cut["fn"] != cut["fn"]:
                raise ValueError("Inconsistent threshold decomposition")
            lines.append(f"| {name} | {gate} | {no_cut['tp']:,} | {cut['tp']:,} | {lost:,} | {no_cut['fn']:,} |")
    lines.extend(("", "阈值 0 是全部 query 的定位机会；未配对项涵盖中心偏移、越过几何视野和同一候选的竞争。"
                  "两项相加等于阈值 0.5 的视野内 FN。视野外 GT 单独计数。"))
    if comparison:
        history = read_json(run / "epoch_metrics.json")
        best = max(history, key=lambda row: (row["selection_mean_f1"], row["val_at_1m"]["f1"] or 0,
                                              -(row["val_at_2m"]["mean_center_error_m"] or 0)))
        overfit = read_json(run / "overfit.json")
        near_before = overfit["snapshots"][0]["metrics"]["2.0"]["[0,10)"]
        near_after = overfit["snapshots"][-1]["metrics"]["2.0"]["[0,10)"]
        lines.extend(("", "## 训练与模型选择", "",
                      "- 用官方 MeanFuser baseline 初始化，冻结共享 BEV。训练集仍是原 navtrain 的 85,109 帧。"
                      "复用传感器缓存生成相同冻结模型的 FP32 BEV，使用原 30-query OD 头及原车框参数化。"
                      "仅视野内 GT 参与原有训练 Hungarian，保留存在性 BCE、中心与尺寸 L1 和周期航向损失。",
                      f"- 8 帧过拟合检查在训练数据上完成。近距组在 2 m 门槛下的 recall 从 "
                      f"{pct(near_before['recall'])} 到 {pct(near_after['recall'])}，"
                      f"最终匹配中心误差 {near_after['mean_center_error_m']:.3f} m。"
                      f"[小批量记录](overfit.json)",
                      f"- 正常训练 {len(history)} 轮。在完整验证集上用固定阈值 0.5 的 1 m 与 2 m F1 均值选 checkpoint，"
                      f"最佳第 **{best['epoch']}** 轮，选择分数 **{pct(best['selection_mean_f1'])}**。"
                      "同分时先比较 1 m F1，再比较 2 m 匹配中心误差。"
                      f"[逐轮指标](epoch_metrics.json) · [最佳权重](best.ckpt)",
                      "",
                      "这组对照同时改变监督范围和中心定位损失，衡量的是整个确定性视野内基线。"
                      "单独判断 Laplace 的作用需从该确定性权重出发，在相同视野与训练条件下打开中心和四角 NLL。"))
    lines.extend(("", "## 固定 navtest 叠图", "",
                  "实拍上黄色框标出模型保留区域，编号对应 BEV GT。绿色为视野内，灰色为排除的 GT。"
                  "预测叠图分别标出 TP、FP、FN，蓝字为配对中心距离。三帧用于定性检查，数值总表使用独立的 navtrain 验证切分。"))
    if comparison:
        figures(lines, run, "comparison_2m", "### 2 m")
        figures(lines, run, "comparison_1m", "### 1 m")
    else:
        figures(lines, run, "joint_overlays_2m", "### 2 m")
    path = run / ("comparison.md" if comparison else "joint_diagnosis.md")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--comparison", action="store_true")
    args = parser.parse_args()
    make_report(args.run, comparison=args.comparison)

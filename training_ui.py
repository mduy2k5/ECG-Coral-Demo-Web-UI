"""Presentation components. Data generation is kept in the preview adapter."""
import json
import numpy as np
import pandas as pd
import streamlit as st
from demo_flow import model_config
from preview_data import make_report
from prediction_chart import CLASS_COLORS, CLASS_DESCRIPTIONS, beat_regions, class_distribution, prediction_figure
from ecg_timeline import synced_timeline


def timeline(waveform, key, regions):
    with st.container(key="ecg_canvas", border=True):
        a, b, c = st.columns([2.8, .8, 1.05], vertical_alignment="center")
        if regions:
            a.markdown('<div class="beat-legend">' + ''.join(
                f'<span class="legend-item" tabindex="0" aria-describedby="legend-{label}">'
                f'<i style="background:{color}"></i>{label}'
                f'<span class="legend-tooltip" role="tooltip" id="legend-{label}">'
                f'<b>Nhóm {label}</b>{CLASS_DESCRIPTIONS[label]}</span></span>'
                for label, color in CLASS_COLORS.items()) + '</div>', unsafe_allow_html=True)
        else:
            a.markdown('<div class="beat-legend"><span><i style="background:#087f8c"></i>Đỉnh R</span>'
                       '<small>Chưa gán nhãn nhóm nhịp</small></div>', unsafe_allow_html=True)
        span = b.selectbox("Cửa sổ", [5, 10, 20, 30], index=1,
                           format_func=lambda n: f"{n} giây", key=f"span_{key}",
                           label_visibility="collapsed")
        duration = len(waveform["signal"]) / waveform["fs"]
        max_start = max(0., duration - span)
        start_key = f"start_{key}"
        if start_key not in st.session_state:
            st.session_state[start_key] = 0.
        st.session_state[start_key] = min(max_start, max(0., st.session_state[start_key]))
        with c.popover("Tùy chọn", icon=":material/tune:", width="stretch"):
            labels = st.checkbox("Hiện nhãn trên nhịp", value=True, key=f"labels_{key}")
            if regions:
                def jump():
                    index = st.session_state[f"beat_{key}"]
                    st.session_state[start_key] = min(max_start, max(0.,
                        regions[index]["sample"] / waveform["fs"] - span / 2))
                    command_key = f"timeline_command_{key}"
                    st.session_state[command_key] = st.session_state.get(command_key, 0) + 1
                st.selectbox("Đi đến nhịp", list(range(len(regions))),
                             format_func=lambda i: f"Nhịp {regions[i]['beat']} · {regions[i]['prediction']} · "
                                                   f"{regions[i]['sample'] / waveform['fs']:.2f} s",
                             key=f"beat_{key}", on_change=jump)
            st.caption("Màu nền ngăn cách vùng hiển thị quanh đỉnh R; không phải cửa sổ đầu vào mô hình.")
        start = st.session_state[start_key]
        fig = prediction_figure(waveform["signal"], waveform["fs"], regions, float(start), span,
                                waveform["unit"], labels, full_context=True)
        if not regions:
            import plotly.graph_objects as go
            peaks = waveform["peaks"]
            fig.add_trace(go.Scatter(x=peaks / waveform["fs"], y=waveform["signal"][peaks],
                                    mode="markers", marker=dict(color="#087f8c", size=6),
                                    name="Đỉnh R", hovertemplate="Đỉnh R · %{x:.3f} s<extra></extra>"))
        synced_timeline(fig, duration, span, key=key, start_key=start_key)
        st.caption("Kéo ngang để xem tín hiệu · Nhấp đúp để trở về cửa sổ đã chọn")


def render_chart(record, detection, report=None):
    waveform = {"signal": record.signal[:, 0], "fs": record.fs, "unit": record.units[0],
                "peaks": detection["peaks"]}
    regions = beat_regions(report["predictions"], record.fs, len(record.signal), detection["peaks"]) if report else []
    revision = st.session_state.get("record_revision", 0)
    timeline(waveform, f"preview_{record.name}_{record.duration}_{bool(report)}_{revision}", regions)


def render_training_button(record, detection, disabled=False):
    label = "Chạy lại" if st.session_state.get("stage") == "result" else "Huấn luyện & dự đoán"
    if st.button(label, icon=":material/play_arrow:", type="primary", width="stretch", disabled=disabled):
        show_training_config(record, detection)


@st.dialog("Cấu hình xử lý ECG", width="large", position="center")
def show_training_config(record, detection):
    defaults = model_config()
    st.caption(f"{record.name} · {record.duration:g} giây · {len(detection['peaks'])} đỉnh R minh họa")
    a, b, c = st.columns(3)
    epochs = a.number_input("Số epoch", 1, 1000, defaults["epochs"], key="config_epochs")
    batch = b.selectbox("Batch size", [8, 16, 32, 64], index=2, key="config_batch")
    steps = c.number_input("Lô tối đa / epoch", 1, 4096, defaults["steps_per_epoch"], key="config_steps")
    with st.expander("Tham số nâng cao"):
        a, b, c = st.columns(3)
        device = a.selectbox("Thiết bị", ["auto", "cuda", "cpu"],
                             format_func=lambda s: {"auto": "Tự động", "cuda": "GPU NVIDIA", "cpu": "CPU"}[s],
                             key="config_device")
        lr = b.number_input("Learning rate", .000001, .01, defaults["lr"], step=.000001,
                            format="%.6f", key="config_lr")
        coral = c.number_input("Trọng số CORAL tối đa", 0., 1., defaults["coral_weight"],
                               step=.005, format="%.3f", key="config_coral", disabled=not defaults["coral_enabled"])
        a, b = st.columns(2)
        source = a.number_input("Nhịp train / người nguồn", 16, 512, 64, step=16, key="config_source_cap")
        val = b.number_input("Nhịp kiểm định / người nguồn", 16, 512, 32, step=16, key="config_val_cap")
        a, b = st.columns(2)
        warmup = a.number_input("Epoch học nguồn trước CORAL", 0, 999, 5,
                                key="config_warmup", disabled=not defaults["coral_enabled"])
        ramp = b.number_input("Epoch tăng dần CORAL", 0, 1000, 10,
                              key="config_ramp", disabled=not defaults["coral_enabled"])
    st.markdown(f'<div class="run-summary"><span>RR chuẩn hóa <b>{"Bật" if defaults["rr_enabled"] else "Tắt"}</b></span>'
                f'<span>Deep CORAL <b>{"Bật" if defaults["coral_enabled"] else "Tắt"}</b></span>'
                f'<span>Tối đa <b>{epochs * steps:,} lô</b></span></div>', unsafe_allow_html=True)
    st.caption("Minh họa thao tác · Không huấn luyện mô hình.")
    if st.button("Bắt đầu", type="primary", icon=":material/play_arrow:", width="stretch"):
        config = {**defaults, "epochs": int(epochs), "batch_size": int(batch),
                  "steps_per_epoch": int(steps), "device": device, "lr": float(lr),
                  "coral_weight": float(coral) if defaults["coral_enabled"] else 0.,
                  "source_per_patient": int(source), "validation_per_patient": int(val),
                  "coral_warmup_epochs": int(warmup), "coral_ramp_epochs": int(ramp)}
        st.session_state.preview_config = config
        st.session_state.report = make_report(record, detection, config)
        st.session_state.stage = "result"
        st.rerun(scope="app")


@st.dialog("Chi tiết kết quả", width="large", position="center")
def show_details(record, detection, report=None):
    st.caption(f"{record.name} · Dữ liệu tổng hợp minh họa")
    summary, beats, training = st.tabs(["Tổng quan", "Danh sách nhịp", "Lượt chạy"])
    with summary:
        a, b, c = st.columns(3)
        a.metric("Nhịp minh họa", len(detection["peaks"]))
        b.metric("Thời lượng", f"{record.duration} giây")
        c.metric("Đạo trình", "II")
        if report:
            distribution = pd.DataFrame(class_distribution(report["predictions"])).rename(
                columns={"label": "Nhóm nhịp", "count": "Số nhịp", "percentage": "Tỷ lệ (%)"})
            st.dataframe(distribution,
                         hide_index=True, width="stretch",
                         column_config={"Số nhịp": st.column_config.NumberColumn(format="%d"),
                                        "Tỷ lệ (%)": st.column_config.NumberColumn(format="%.1f")})
            st.caption("Phân bố nhãn minh họa, không thể hiện độ chính xác.")
        else:
            st.caption("Đỉnh R đã sẵn sàng. Chạy demo để xem các nhóm nhịp.")
    with beats:
        if report:
            frame = pd.DataFrame(report["predictions"]).rename(columns={
                "beat": "Nhịp", "sample": "Vị trí mẫu", "time_s": "Thời gian (s)",
                "prediction": "Nhóm nhịp", "probability": "Điểm minh họa"})
            frame = frame.drop(columns=["preview"], errors="ignore")
            frame = frame[["Nhịp", "Thời gian (s)", "Nhóm nhịp", "Điểm minh họa", "Vị trí mẫu"]]
        else:
            frame = detection["table"].rename(columns={"Mẫu": "Vị trí mẫu"})
            frame = frame[["Nhịp", "Thời gian (s)", "RR (ms)", "Vị trí mẫu"]]
        st.dataframe(frame, hide_index=True, width="stretch", column_config={
            "Nhịp": st.column_config.NumberColumn(format="%d", width="small"),
            "Thời gian (s)": st.column_config.NumberColumn(format="%.3f"),
            "Vị trí mẫu": st.column_config.NumberColumn(format="%d"),
            "RR (ms)": st.column_config.NumberColumn(format="%.0f"),
            "Điểm minh họa": st.column_config.NumberColumn(format="%.3f",
                help="Giá trị tổng hợp từ 0 đến 1 để minh họa giao diện."),
        })
        st.download_button("Tải bảng nhịp CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                           file_name="preview_beats.csv", mime="text/csv", icon=":material/download:")
    with training:
        if report:
            config = report["config"]
            st.caption("Loss minh họa, không phải kết quả huấn luyện.")
            st.dataframe(pd.DataFrame(report["history"])[["epoch", "ce_loss", "coral_loss"]],
                         hide_index=True, width="stretch", column_config={
                             "epoch": st.column_config.NumberColumn("Epoch", format="%d"),
                             "ce_loss": st.column_config.NumberColumn("CE loss", format="%.3f"),
                             "coral_loss": st.column_config.NumberColumn("CORAL loss", format="%.3f"),
                         })
            with st.expander("Toàn bộ cấu hình"):
                st.json({key: value for key, value in config.items() if key != "model"})
            st.download_button("Tải báo cáo JSON", json.dumps(report, ensure_ascii=False, indent=2),
                               file_name="preview_report.json", mime="application/json", icon=":material/download:")
        else:
            st.caption("Chưa có lượt chạy trên bản ghi này.")

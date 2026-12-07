"""ECG research demo shell. Processing is supplied by the explicit preview adapter."""
from html import escape
from pathlib import Path
import streamlit as st
from demo_flow import DEMO_SECONDS, model_config
from preview_data import make_patient, make_report
from training_ui import render_chart, render_training_button, show_details

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="ECG Studio · RR & CORAL", page_icon=":material/monitor_heart:",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT/'ui.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.session_state.setdefault("stage", "empty")


def ensure_patient():
    if "record" not in st.session_state:
        record, detection, files = make_patient(seconds=st.session_state.get("demo_seconds", 60))
        st.session_state.update(record=record, detection=detection, patient_files=files)


def go(stage):
    ensure_patient()
    st.session_state.stage = stage
    if stage == "result":
        st.session_state.report = make_report(
            st.session_state.record, st.session_state.detection,
            st.session_state.get("preview_config", model_config()))


def load_patient():
    names = [file.name for file in st.session_state.get("patient_uploads", [])]
    record, detection, files = make_patient(names, st.session_state.get("demo_seconds", 60))
    st.session_state.update(record=record, detection=detection, patient_files=files, stage="loaded")
    st.session_state.record_revision = st.session_state.get("record_revision", 0) + 1
    st.session_state.pop("report", None)
    for key in list(st.session_state):
        if key.startswith(("start_preview_", "span_preview_", "beat_preview_", "labels_preview_")):
            del st.session_state[key]


def reset_demo():
    st.session_state.stage = "empty"
    for key in ("record", "detection", "report", "patient_files", "preview_config", "patient_uploads"):
        st.session_state.pop(key, None)


def steps(stage):
    active = 1 if stage == "empty" else 3 if stage == "result" else 2
    labels = ("Nạp bản ghi", "Cấu hình mô hình", "Khám phá kết quả")
    items = []
    for n, label in enumerate(labels, 1):
        status = "done" if n < active else "active" if n == active else ""
        items.append(f'<div class="flow-step {status}"><span>{n:02}</span>{label}</div>')
    st.markdown('<div class="flow-steps">' + "".join(items) + '</div>', unsafe_allow_html=True)


def upload_form(empty=False):
    with st.container(border=True, key="upload_panel"):
        if empty:
            st.markdown('<div class="section-kicker">01 / DỮ LIỆU ĐẦU VÀO</div>', unsafe_allow_html=True)
            st.subheader("Bắt đầu với một bản ghi ECG")
            st.caption("Chọn cặp tệp .hea / .dat hoặc mở bản ghi minh họa có sẵn.")
        with st.form("patient_upload", border=False):
            a, b, c = st.columns([3, 1, 1.1], vertical_alignment="bottom")
            a.file_uploader("Bản ghi ECG (.hea + .dat)", type=["hea", "dat"],
                            accept_multiple_files=True, max_upload_size=25, key="patient_uploads",
                            help="Ở chế độ minh họa, chỉ tên tệp được dùng; tín hiệu được tạo tổng hợp.")
            b.selectbox("Thời lượng", DEMO_SECONDS, index=1, key="demo_seconds",
                        format_func=lambda s: "30 giây" if s == 30 else "1 phút")
            c.form_submit_button("Nạp bản ghi", type="primary", width="stretch", on_click=load_patient)
        st.caption("Chỉ sử dụng tên tệp; tín hiệu được tạo tổng hợp.")


# Single-screen header keeps the demo focused on beat classification.
with st.container(key="product_header"):
    brand, tools = st.columns([6, 1], vertical_alignment="center")
    brand.markdown('<div class="brand"><span class="brand-icon">∿</span><div>ECG Studio'
                   '<small>RR &amp; DEEP CORAL</small></div></div>', unsafe_allow_html=True)
    with tools.popover("Thiết lập", icon=":material/tune:", width="stretch"):
        st.caption("CÔNG CỤ TRÌNH DIỄN")
        st.button("Về màn hình bắt đầu", on_click=reset_demo, width="stretch")
        with st.expander("Xem trạng thái giao diện"):
            stages = {"Nạp tệp": "empty", "Đã nạp": "loaded", "Đang xử lý": "training",
                      "Có kết quả": "result", "Lỗi": "error"}
            selected = st.selectbox("Trạng thái cần xem", list(stages), key="debug_stage")
            st.button("Mở trạng thái", on_click=go, args=(stages[selected],), width="stretch")

stage = st.session_state.stage
st.markdown('<div class="page-heading"><div><div class="section-kicker">PHÂN LOẠI NHỊP ECG LIÊN BỆNH NHÂN</div>'
            '<h1>Từ tín hiệu đến từng nhịp tim</h1></div>'
            '<span class="status-pill preview"><i></i>Dữ liệu minh họa</span></div>', unsafe_allow_html=True)
steps(stage)

if stage == "empty":
    upload_form(empty=True)
    with st.container(key="welcome_panel"):
        st.markdown('<div class="welcome-wave"><svg viewBox="0 0 900 90" role="img" aria-label="Đường nét ECG minh họa">'
                    '<path d="M0 54 H140 L156 47 L173 54 H239 L255 64 L269 14 L285 77 L301 54 H350 '
                    'Q375 20 400 54 H500 L516 47 L533 54 H599 L615 64 L629 14 L645 77 L661 54 H710 '
                    'Q735 20 760 54 H900" fill="none" stroke="currentColor" stroke-width="2.2"/></svg></div>'
                    '<h3>Phân loại và quan sát từng nhịp ECG</h3>'
                    '<p>Dạng sóng &amp; STFT <b>→</b> CNN–Transformer <b>→</b> Nhóm nhịp N / S / V / F / Q</p>'
                    '<div class="feature-tags"><span>RR chuẩn hóa · Ngữ cảnh nhịp</span>'
                    '<span>Deep CORAL · Căn chỉnh đặc trưng</span></div>', unsafe_allow_html=True)
    st.stop()

ensure_patient()
record, detection = st.session_state.record, st.session_state.detection
with st.container(key="record_strip"):
    a, b = st.columns([4, 1], vertical_alignment="center")
    a.markdown(f'<div class="record-name"><span class="record-icon">∿</span><strong>{escape(record.name)}</strong>'
               '<span class="record-subtitle">Bản ghi minh họa</span></div>', unsafe_allow_html=True)
    with b.popover("Đổi bản ghi", icon=":material/upload_file:", width="stretch"):
        upload_form()
    cells = st.columns(4)
    rr = float(detection["table"]["RR (ms)"].dropna().median())
    for cell, label, value in zip(cells, ["Thời lượng", "Đỉnh R minh họa", "Đạo trình", "RR trung vị"],
                                  [f"{record.duration} giây", str(len(detection["peaks"])), "II", f"{rr:.0f} ms"]):
        cell.markdown(f'<div class="record-stat"><span>{label}</span><strong>{value}</strong></div>', unsafe_allow_html=True)

if stage == "training":
    st.info("Minh họa trạng thái xử lý · Không có tác vụ huấn luyện chạy nền.")
    st.progress(.55, text="Chuẩn bị đặc trưng → Huấn luyện → Dự đoán")
    a, b = st.columns([1, 1])
    a.button("Xem kết quả minh họa", type="primary", on_click=go, args=("result",))
    b.button("Quay lại cấu hình", on_click=go, args=("loaded",))
elif stage == "error":
    st.error("Chưa thể hoàn tất lượt xử lý. Đây là trạng thái lỗi minh họa.")
    st.button("Thử lại bản demo", on_click=go, args=("result",))

report = st.session_state.get("report") if stage == "result" else None
with st.container(key="analysis_actions"):
    a, b, c = st.columns([2.5, 1, 1.3], vertical_alignment="center")
    a.markdown('<div class="panel-title">Tín hiệu &amp; nhãn nhịp</div>'
               + (f'<div class="panel-hint">Đã gán nhãn {report["target_beats"]} nhịp</div>' if report else
                  '<div class="panel-hint">Đỉnh R đã sẵn sàng để phân loại.</div>'), unsafe_allow_html=True)
    if b.button("Chi tiết", icon=":material/analytics:", width="stretch", disabled=stage == "training"):
        show_details(record, detection, report)
    with c:
        render_training_button(record, detection, disabled=stage == "training")
render_chart(record, detection, report)
if report:
    from prediction_chart import CLASS_COLORS, class_distribution
    st.markdown('<div class="distribution-heading"><strong>Phân bố nhãn</strong>'
                '<span>Tỷ lệ nhịp minh họa · Không thể hiện độ chính xác</span></div>', unsafe_allow_html=True)
    cols = st.columns(5)
    for col, item in zip(cols, class_distribution(report["predictions"])):
        label, count, percentage = item["label"], item["count"], item["percentage"]
        color = CLASS_COLORS[label]
        col.markdown(f'<div class="class-card" style="--class-color:{color}"><span>Nhóm {label}</span>'
                     f'<div class="class-card-values"><strong>{count}<small> nhịp</small></strong>'
                     f'<b>{percentage:.1f}<small>%</small></b></div></div>', unsafe_allow_html=True)
st.markdown('<div class="page-footer">ECG Studio · Nghiên cứu RR–CORAL'
            '<span>Giao diện minh họa · Không dùng để chẩn đoán</span></div>', unsafe_allow_html=True)

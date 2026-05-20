import os
import sys
import tempfile
from pathlib import Path
import pandas as pd
import gradio as gr
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure project root is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from extract import (
    PassportExtractor,
    format_fly_baghdad,
    format_fly_dubai,
    format_iraqi,
)

# =========================
# 🔥 LAZY INITIALIZATION (IMPORTANT FIX)
# =========================
EXTRACTOR = None

def get_extractor():
    global EXTRACTOR
    if EXTRACTOR is None:
        print("Initializing Passport Extractor...")
        EXTRACTOR = PassportExtractor(use_gpu=False)
        print("Extractor initialized.")
    return EXTRACTOR


MAX_FILE_SIZE_MB = 100

ALLOWED_FILE_TYPES = [
    ".png", ".jpg", ".jpeg", ".pdf",
    ".avif", ".webp", ".bmp", ".tiff",
]


# =========================
# FORMATTER
# =========================
def _format_data(good_results, airline):
    if airline == "Fly Dubai":
        return format_fly_dubai(good_results)
    if airline == "Iraqi":
        return format_iraqi(good_results)
    if airline == "Fly Baghdad":
        return format_fly_baghdad(good_results)
    return pd.DataFrame(good_results)


# =========================
# MAIN PROCESS FUNCTION
# =========================
def process_files(files, airline, export_all_files, progress=gr.Progress()):
    if not files:
        return None, "No files uploaded.", None, None

    start_time = time.time()
    all_results = []
    problematic_files = []
    total_files = len(files)

    extractor = get_extractor()

    def _uploaded_path(file_obj):
        if isinstance(file_obj, (str, os.PathLike)):
            return os.fspath(file_obj)
        if hasattr(file_obj, "name"):
            return file_obj.name
        if isinstance(file_obj, dict):
            return file_obj.get("path") or file_obj.get("name")
        return None

    def process_single_file(file_obj):
        file_path = _uploaded_path(file_obj)

        if not file_path:
            return [], {
                "file_name": "unknown",
                "reason": f"Unsupported upload object: {type(file_obj).__name__}",
            }

        file_name = Path(file_path).name
        ext = os.path.splitext(file_name)[1].lower()

        # size check
        if os.path.getsize(file_path) > MAX_FILE_SIZE_MB * 1024 * 1024:
            return [], {
                "file_name": file_name,
                "reason": f"File too large. Max {MAX_FILE_SIZE_MB} MB allowed.",
            }

        try:
            file_results = []

            # PDF processing
            if ext == ".pdf":

                def pdf_progress(p):
                    progress(
                        (completed_files / total_files) + (p * (1 / total_files)),
                        desc=f"Processing {file_name}...",
                    )

                file_results = extractor.process_pdf(
                    file_path,
                    progress_callback=pdf_progress,
                    airline=(airline or "Default").lower(),
                ) or []

            # Image processing
            else:
                result = extractor.get_data(
                    file_path,
                    airline=(airline or "Default").lower(),
                )
                if result:
                    file_results = [result]

        except Exception as e:
            return [], {
                "file_name": file_name,
                "reason": f"Error: {e}",
            }

        mrz_found = False
        for res in file_results:
            res["source_file"] = file_name
            if res.get("mrz_found"):
                mrz_found = True

        if not file_results:
            return [], {
                "file_name": file_name,
                "reason": "No passport data detected",
            }

        if not mrz_found:
            return [], {
                "file_name": file_name,
                "reason": "MRZ data not found",
            }

        return file_results, None

    # =========================
    # MULTI THREAD EXECUTION
    # =========================
    completed_files = 0

    with ThreadPoolExecutor(max_workers=4) as executor:
        future_to_file = {
            executor.submit(process_single_file, f): f for f in files
        }

        for future in as_completed(future_to_file):
            completed_files += 1
            try:
                file_results, file_problem = future.result()
            except Exception as e:
                file_results = []
                file_problem = {
                    "file_name": "unknown",
                    "reason": str(e),
                }

            all_results.extend(file_results)

            if file_problem:
                problematic_files.append(file_problem)

    good_results = [r for r in all_results if r.get("mrz_found")]
    duration = round(time.time() - start_time, 2)

    # =========================
    # NO RESULTS CASES
    # =========================
    if not good_results and problematic_files:
        msg = f"No data extracted. (Time: {duration}s)\n\nProblems:\n"
        msg += "\n".join([f"- {p['file_name']}: {p['reason']}" for p in problematic_files])
        return None, msg, None, None

    if not good_results:
        return None, f"No data extracted. (Time: {duration}s)", None, None

    # =========================
    # OUTPUT
    # =========================
    df = _format_data(good_results, airline)

    status_msg = (
        f"Extracted {len(good_results)} passport(s) "
        f"from {total_files} file(s) in {duration}s."
    )

    if problematic_files:
        status_msg += "\n\nProblems:\n"
        status_msg += "\n".join(
            [f"- {p['file_name']}: {p['reason']}" for p in problematic_files]
        )

    # save files
    csv_path = tempfile.mktemp(suffix=".csv")
    excel_path = tempfile.mktemp(suffix=".xlsx")

    df.to_csv(csv_path, index=False)
    df.to_excel(excel_path, index=False)

    return df, status_msg, csv_path, excel_path


# =========================
# UI
# =========================
def main():
    with gr.Blocks(title="Passport OCR Extractor") as demo:

        gr.Markdown("# Passport OCR Extractor")

        with gr.Row():
            with gr.Column(scale=1):
                airline = gr.Dropdown(
                    choices=["Default", "Fly Dubai", "Iraqi", "Fly Baghdad"],
                    value="Default",
                    label="Airline Format",
                )

                file_input = gr.File(
                    file_count="multiple",
                    label="Upload Passports",
                    file_types=ALLOWED_FILE_TYPES,
                )

                extract_btn = gr.Button("Extract Data", variant="primary")

            with gr.Column(scale=2):
                status_output = gr.Markdown()
                table_output = gr.Dataframe(label="Extracted Data")

                with gr.Row():
                    csv_download = gr.File(label="Download CSV")
                    excel_download = gr.File(label="Download Excel")

        extract_btn.click(
            fn=process_files,
            inputs=[file_input, airline, gr.State(False)],
            outputs=[table_output, status_output, csv_download, excel_download],
        )

    port = int(os.environ.get("PORT", 7860))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        show_error=True
    )


if __name__ == "__main__":
    main()

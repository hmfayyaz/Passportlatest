import os
import cv2
import numpy as np
import easyocr
import ssl
import re
import string as st
import logging
import pandas as pd
import tempfile
import fitz  # PyMuPDF
import shutil
import pycountry
from datetime import datetime, date
from passporteye import read_mrz

# ---------------------------------------------------
# CONFIGURATION & SETTINGS
# ---------------------------------------------------
OCR_LANGUAGES = ["en"]
USE_GPU = False

# ---------------------------------------------------
# LOGGING & UTILS
# ---------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def clean_string(text):
    if not text:
        return ""
    return "".join(i for i in str(text) if i.isalnum()).upper()


def clean_name_field(text):
    if not text:
        return ""
    text = str(text).upper()
    text = re.sub(r"([<KG]){6,}$", "", text)
    text = text.replace("<", " ")
    text = "".join(c for c in text if not c.isdigit())
    tokens = [token for token in text.split() if token]
    while tokens and (
        re.fullmatch(r"([A-Z])\1{2,}", tokens[-1])
        or re.fullmatch(r"[KG]{2,}", tokens[-1])
    ):
        tokens.pop()
    return " ".join(tokens).strip()


def parse_mrz_names(line1):
    if not line1:
        return "", ""
    name_field = line1[5:44] if len(line1) >= 6 else line1
    name_field = re.sub(r"([<KG]){6,}$", "", name_field)
    parts = name_field.split("<<", 1)
    surname = clean_name_field(parts[0])
    given = clean_name_field(parts[1] if len(parts) > 1 else "")
    return surname, given


def clean_mrz_line(line):
    if not line:
        return ""
    line = line.upper().replace(" ", "")
    allowed = set(st.ascii_uppercase + st.digits + "<")
    line = "".join([c for c in line if c in allowed])
    p_start = line.find("P<")
    if 0 <= p_start <= 3:
        line = line[p_start:]
    elif len(line) > 44:
        line = line[-44:]
    if len(line) < 44:
        line += "<" * (44 - len(line))
    return line[:44]


def mrz_check_digit(value):
    weights = [7, 3, 1]
    total = 0
    for i, char in enumerate(value):
        if char.isdigit():
            number = int(char)
        elif "A" <= char <= "Z":
            number = ord(char) - ord("A") + 10
        elif char == "<":
            number = 0
        else:
            number = 0
        total += number * weights[i % 3]
    return str(total % 10)


def normalize_mrz_digits(text):
    table = str.maketrans(
        {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "S": "5", "B": "8"}
    )
    return (text or "").upper().translate(table)


def valid_yymmdd(text):
    text = normalize_mrz_digits(text)
    if len(text) != 6 or not text.isdigit():
        return False
    try:
        month = int(text[2:4])
        day = int(text[4:6])
        return 1 <= month <= 12 and 1 <= day <= 31
    except:
        return False


def normalize_country_code(code):
    if not code:
        return ""
    code = code.upper().translate(
        str.maketrans({"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "8": "B"})
    )
    code = "".join(c for c in code if c.isalpha())
    if len(code) != 3:
        return ""
    if pycountry.countries.get(alpha_3=code):
        return code
    return ""


def clean_mrz_line2(line):
    if not line:
        return ""
    line = line.upper().replace(" ", "")
    allowed = set(st.ascii_uppercase + st.digits + "<")
    line = "".join([c for c in line if c in allowed])
    if len(line) <= 44:
        return (line + "<" * (44 - len(line)))[:44]

    def score(candidate):
        doc = candidate[0:9]
        doc_check = candidate[9]
        nationality = normalize_country_code(candidate[10:13])
        dob = normalize_mrz_digits(candidate[13:19])
        dob_check = candidate[19]
        expiry = normalize_mrz_digits(candidate[21:27])
        expiry_check = candidate[27]
        value = 0
        value += 12 if doc_check.isdigit() and mrz_check_digit(doc) == doc_check else 0
        value += 10 if nationality else 0
        value += 14 if valid_yymmdd(dob) else 0
        value += 18 if dob_check.isdigit() and mrz_check_digit(dob) == dob_check else 0
        value += 8 if candidate[20] in "MFX<" else 0
        value += 14 if valid_yymmdd(expiry) else 0
        value += 18 if expiry_check.isdigit() and mrz_check_digit(expiry) == expiry_check else 0
        value += sum(1 for c in candidate[13:19] + candidate[21:27] if c in st.digits + "OQDISBL")
        value -= sum(1 for c in candidate[:9] if c == "<")
        return value

    windows = [line[i : i + 44] for i in range(0, len(line) - 43)]
    return max(windows, key=score)


def clean_mrz_date(text):
    return normalize_mrz_digits(text)


def parse_mrz_line2(line):
    line = clean_mrz_line2(line)
    if not line:
        return {}

    passport_number = clean_string(line[0:9]).replace("O", "0")
    nationality = normalize_country_code(line[10:13])
    dob = normalize_mrz_digits(line[13:19])
    sex = get_sex(line[20])
    expiry = normalize_mrz_digits(line[21:27])

    dob_ok = valid_yymmdd(dob) and line[19].isdigit() and mrz_check_digit(dob) == line[19]
    expiry_ok = valid_yymmdd(expiry) and line[27].isdigit() and mrz_check_digit(expiry) == line[27]

    return {
        "passport_number": passport_number,
        "nationality": nationality,
        "date_of_birth": dob if dob_ok else "",
        "sex": sex if sex in ["M", "F"] else "",
        "expiration_date": expiry if expiry_ok else "",
    }


def get_country_name(code):
    code = normalize_country_code(str(code))
    country = pycountry.countries.get(alpha_3=code) if code else None
    return country.name.upper() if country else code


def get_sex(code):
    code = str(code).upper() if code else ""
    return code if code in ["M", "F"] else ("M" if code == "0" else code)


# ---------------------------------------------------
# FORMATTING
# ---------------------------------------------------
def calculate_passenger_type(dob_str):
    if not dob_str or "â€¢" in dob_str:
        return "Adult", "ADT"
    try:
        dob = None
        for fmt in ("%d/%m/%Y", "%d/%m/%y", "%d%b%y", "%y%m%d"):
            try:
                dob = datetime.strptime(dob_str, fmt).date()
                break
            except:
                continue
        if not dob:
            return "Adult", "ADT"
        today = date.today()
        age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        if age < 2:
            return "Infant", "INF"
        if age < 12:
            return "Child", "CHD"
        return "Adult", "ADT"
    except:
        return "Adult", "ADT"


def format_date(raw_date, fmt="%d/%m/%Y"):
    if not raw_date:
        return ""
    try:
        dt = datetime.strptime(raw_date, "%y%m%d")
        return dt.strftime(fmt).upper()
    except:
        return raw_date


def format_fly_dubai(results):
    rows = []
    for res in results:
        sex = res.get("sex", "").upper()
        dob = format_date(res.get("date_of_birth", ""), "%d%b%y")
        exp = format_date(res.get("expiration_date", ""), "%d%b%y")
        _, ptc = calculate_passenger_type(format_date(res.get("date_of_birth", "")))
        rows.append(
            {
                "Last Name": res.get("surname", ""),
                "First Name and Middle Name": res.get("name", ""),
                "Title": "MR" if sex == "M" else "MRS",
                "PTC": ptc,
                "Gender": sex,
                "Date of Birth": dob,
                "Passport Number": res.get("passport_number", ""),
                "Passport Nationality": (res.get("nationality") or "")[:3],
                "Passport Expiry Date": exp,
            }
        )
    return pd.DataFrame(rows)


def format_iraqi(results):
    rows = []
    for res in results:
        sex = res.get("sex", "").upper()
        dob = format_date(res.get("date_of_birth", ""), "%d/%m/%y")
        ptype, _ = calculate_passenger_type(format_date(res.get("date_of_birth", "")))
        rows.append(
            {
                "TYPE": ptype,
                "TITLE": "MR" if sex == "M" else "MRS",
                "FIRST NAME": res.get("name", ""),
                "LAST NAME": res.get("surname", ""),
                "DOB (DD/MM/YY)": dob,
                "GENDER": "Male" if sex == "M" else "Female",
            }
        )
    return pd.DataFrame(rows)


def format_fly_baghdad(results):
    rows = []
    for i, res in enumerate(results):
        sex = res.get("sex", "").upper()
        dob = format_date(res.get("date_of_birth", ""))
        exp = format_date(res.get("expiration_date", ""))
        _, ptc = calculate_passenger_type(dob)
        nat = (res.get("nationality") or "")[:3]
        rows.append(
            {
                "Sequence": i + 1,
                "Pax Type": ptc,
                "Title": "MR" if sex == "M" else "MRS",
                "First Name": res.get("name", ""),
                "Last Name": res.get("surname", ""),
                "Gender": "MALE" if sex == "M" else "FEMALE",
                "DOB (dd/mm/yyyy)": dob,
                "Nationality": get_country_name(nat),
                "Passport Number": res.get("passport_number", ""),
                "Passport Expiry (dd/mm/yyyy)": exp,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------
# CORE EXTRACTOR
# ---------------------------------------------------
class PassportExtractor:
    def __init__(self, use_gpu=USE_GPU):
        # Fix SSL for model downloads
        try:
            ssl._create_default_https_context = ssl._create_unverified_context
        except:
            pass

        # Initialize EasyOCR with default system paths
        self.reader = easyocr.Reader(OCR_LANGUAGES, gpu=use_gpu, verbose=False)
        self.has_tesseract = shutil.which("tesseract") is not None
        if not self.has_tesseract:
            logger.info("Tesseract not found. Skipping PassportEye and using EasyOCR.")

    def crop_mrz_section(self, img_path, top_crop_ratio=0.62):
        img = cv2.imread(img_path)
        if img is None:
            return img_path, False

        height = img.shape[0]
        crop_start = int(height * top_crop_ratio)
        crop_start = min(max(crop_start, 0), height - 1)
        mrz_img = img[crop_start:height, :]

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            cropped_path = tmp.name

        cv2.imwrite(cropped_path, mrz_img)
        return cropped_path, True

    def preprocess_for_ocr(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            return []

        variants = [img]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        variants.append(enhanced)

        sharp = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
        sharp = cv2.addWeighted(enhanced, 1.6, sharp, -0.6, 0)
        variants.append(sharp)
        return variants

    def _find_mrz_lines(self, candidates):
        for i, c in enumerate(candidates):
            p_start = c.find("P<")
            if 0 <= p_start <= 3:
                c = c[p_start:]
                for next_line in candidates[i + 1 : i + 4]:
                    if len(next_line) >= 35:
                        return c, next_line
        for i in range(len(candidates) - 1):
            first, second = candidates[i], candidates[i + 1]
            if len(first) >= 35 and len(second) >= 35:
                return first, second
        return None, None

    def _mrz_line_boxes(self, image):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5))
        dilated = cv2.dilate(bw, kernel, iterations=2)
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        h, w = gray.shape
        boxes = []
        for contour in contours:
            x, y, box_w, box_h = cv2.boundingRect(contour)
            if box_w > w * 0.25 and box_h > 8:
                pad = 8
                boxes.append(
                    [
                        max(0, x - pad),
                        min(w, x + box_w + pad),
                        max(0, y - pad),
                        min(h, y + box_h + pad),
                    ]
                )

        boxes = sorted(boxes, key=lambda box: box[2])[-2:]
        if len(boxes) == 2:
            return sorted(boxes, key=lambda box: box[2])
        return []

    def extract_mrz_easyocr(self, img_path):
        allow = st.ascii_uppercase + st.digits + "<"
        l1, l2 = None, None
        for image in self.preprocess_for_ocr(img_path):
            boxes = self._mrz_line_boxes(image)
            if not boxes:
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            results = self.reader.recognize(
                gray,
                horizontal_list=boxes,
                free_list=[],
                detail=0,
                allowlist=allow,
                batch_size=2,
            )
            candidates = [
                "".join([c for c in r.upper().replace(" ", "") if c in allow])
                for r in results
                if len(r) >= 25
            ]
            l1, l2 = self._find_mrz_lines(candidates)
            if l1 and l2:
                return l1, l2
        return l1, l2

    def extract_mrz_easyocr_slow(self, img_path):
        allow = st.ascii_uppercase + st.digits + "<"
        best = (None, None)
        for image in self.preprocess_for_ocr(img_path):
            results = self.reader.readtext(
                image,
                detail=0,
                allowlist=allow,
                paragraph=False,
                width_ths=0.9,
                ycenter_ths=0.7,
                contrast_ths=0.05,
                adjust_contrast=0.7,
            )
            candidates = [
                "".join([c for c in r.upper().replace(" ", "") if c in allow])
                for r in results
                if len(r) >= 20
            ]
            l1, l2 = self._find_mrz_lines(candidates)
            if l1 and l2:
                return l1, l2
            if candidates:
                best = self._find_mrz_lines(
                    [c for c in candidates if len(c) >= 30]
                )
        return best

    def get_data(self, img_path, airline="iraqi"):
        ocr_path, should_cleanup = self.crop_mrz_section(img_path)

        # 1. Try PassportEye (Tesseract)
        mrz_data = None
        if self.has_tesseract:
            try:
                mrz = read_mrz(ocr_path)
                if mrz and getattr(mrz, "valid_score", 0) > 20:
                    mrz_data = {
                        "surname": clean_name_field(getattr(mrz, "surname", "")),
                        "name": clean_name_field(getattr(mrz, "names", "")),
                        "passport_number": clean_string(getattr(mrz, "number", "")),
                        "nationality": clean_string(getattr(mrz, "nationality", "")),
                        "date_of_birth": clean_string(
                            getattr(mrz, "date_of_birth", "")
                        ),
                        "sex": get_sex(getattr(mrz, "sex", "")),
                        "expiration_date": clean_string(
                            getattr(mrz, "expiration_date", "")
                        ),
                        "mrz_found": True,
                    }
            except Exception as e:
                logger.info(f"PassportEye failed, using EasyOCR fallback: {e}")

        # 2. Try EasyOCR direct search if Tesseract failed
        if not mrz_data:
            l1, l2 = self.extract_mrz_easyocr(ocr_path)
            if not (l1 and l2):
                l1, l2 = self.extract_mrz_easyocr_slow(ocr_path)
            if not (l1 and l2) and should_cleanup:
                l1, l2 = self.extract_mrz_easyocr_slow(img_path)
            if l1 and l2:
                try:
                    l1, l2 = clean_mrz_line(l1), clean_mrz_line2(l2)
                    surname, given_names = parse_mrz_names(l1)
                    line2_data = parse_mrz_line2(l2)
                    mrz_data = {
                        "surname": surname,
                        "name": given_names,
                        "passport_number": line2_data.get("passport_number", ""),
                        "nationality": line2_data.get("nationality", ""),
                        "date_of_birth": line2_data.get("date_of_birth", ""),
                        "sex": line2_data.get("sex", ""),
                        "expiration_date": line2_data.get("expiration_date", ""),
                        "mrz_found": True,
                    }
                except:
                    pass

        try:
            if mrz_data:
                mrz_data["country"] = get_country_name(mrz_data["nationality"])
                return mrz_data
            return None
        finally:
            if should_cleanup and os.path.exists(ocr_path):
                try:
                    os.remove(ocr_path)
                except Exception as delete_error:
                    logger.warning(
                        f"Could not remove temp cropped file {ocr_path}: {delete_error}"
                    )

    def process_pdf(self, pdf_path, progress_callback=None, airline="iraqi"):
        results = []
        try:
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            for i in range(total_pages):
                if progress_callback:
                    progress_callback((i + 1) / total_pages)
                page = doc.load_page(i)
                pix = page.get_pixmap(
                    matrix=fitz.Matrix(2, 2)
                )  # Better resolution for OCR

                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp_path = tmp.name

                try:
                    pix.save(tmp_path)
                    res = self.get_data(tmp_path, airline=airline)
                    if res:
                        results.append(res)
                finally:
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except Exception as delete_error:
                            logger.warning(
                                f"Could not remove temp file {tmp_path}: {delete_error}"
                            )
            doc.close()
        except Exception as e:
            logger.error(f"PDF processing error: {e}")
            raise e
        return results

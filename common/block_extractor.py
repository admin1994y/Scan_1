import cv2, numpy as np, fitz, os, pickle, pytesseract
from PIL import Image
from typing import Dict, List, Tuple, Optional

class DynamicBlockExtractor:
    def __init__(self, keywords: Dict[str, List[str]]):
        self.min_block_height = 30
        self.max_gap = 50
        self.min_text_area = 500
        self.keywords = keywords

    def load_page_as_image(self, pdf_path, page_num=0):
        doc = fitz.open(pdf_path); page = doc[page_num]
        pix = page.get_pixmap(dpi=300)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def detect_text_regions(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, bin_ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        dil = cv2.dilate(bin_, np.ones((5,10), np.uint8), iterations=1)
        cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(c) for c in cnts
                if cv2.boundingRect(c)[2]*cv2.boundingRect(c)[3] > self.min_text_area
                and cv2.boundingRect(c)[3] > self.min_block_height]

    def group_regions_by_vertical_gap(self, regions):
        if not regions: return []
        regions = sorted(regions, key=lambda r: r[1])
        groups, cur = [], [regions[0]]
        for i in range(1, len(regions)):
            if regions[i][1] - (regions[i-1][1]+regions[i-1][3]) < self.max_gap:
                cur.append(regions[i])
            else:
                groups.append(cur); cur = [regions[i]]
        if cur: groups.append(cur)
        return groups

    def get_group_bounds(self, group):
        x0 = min(r[0] for r in group); y0 = min(r[1] for r in group)
        x1 = max(r[0]+r[2] for r in group); y1 = max(r[1]+r[3] for r in group)
        return (x0, y0, x1-x0, y1-y0)

    def classify_block(self, block_image):
        img = Image.fromarray(cv2.cvtColor(block_image, cv2.COLOR_BGR2RGB))
        text = pytesseract.image_to_string(img, config=r'--oem 3 --psm 6 -l rus').lower()
        scores = {t: sum(1 for w in ws if w.lower() in text)
                  for t, ws in self.keywords.items()}
        return max(scores, key=scores.get) if max(scores.values()) > 0 else 'unknown'

    def extract_blocks_dynamic(self, pdf_path, page_num=0):
        """Возвращает {block_name: (img, (x,y,w,h))}"""
        image = self.load_page_as_image(pdf_path, page_num)
        h, w, _ = image.shape
        groups = self.group_regions_by_vertical_gap(self.detect_text_regions(image))
        blocks = {}
        for i, g in enumerate(groups):
            x, y, bw, bh = self.get_group_bounds(g)
            x, y = max(0, x-10), max(0, y-10)
            bw, bh = min(w-x, bw+20), min(h-y, bh+20)
            img = image[y:y+bh, x:x+bw]
            bt  = self.classify_block(img)
            name = f"{bt}_{i}" if bt in blocks else bt
            blocks[name] = (img, (x, y, bw, bh))
        return blocks


class BlockTemplateLearner:
    """Хранит усреднённые относительные координаты блоков по типу документа."""
    def __init__(self, template_file: str):
        self.template_file = template_file
        self.templates: dict = {}
        if os.path.exists(template_file):
            with open(template_file, 'rb') as f:
                self.templates = pickle.load(f)

    def save(self):
        with open(self.template_file, 'wb') as f:
            pickle.dump(self.templates, f)

    def learn_page(self, doc_type: str, blocks: dict, pdf_path: str, page_num: int):
        doc = fitz.open(pdf_path); page = doc[page_num]
        pw, ph = page.rect.width, page.rect.height
        tpl = self.templates.setdefault(doc_type, {})
        for name, (_, (x, y, bw, bh)) in blocks.items():
            rec = tpl.setdefault(name, {'coords': []})
            rec['coords'].append((x/pw, y/ph, (x+bw)/pw, (y+bh)/ph))

    def get_template(self, doc_type: str) -> Optional[dict]:
        if doc_type not in self.templates: return None
        out = {}
        for name, data in self.templates[doc_type].items():
            if data['coords']:
                out[name] = tuple(np.mean(np.array(data['coords']), axis=0))
        return out or None
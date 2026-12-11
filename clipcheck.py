"""Zero-shot "is this a document worth filing?" check with a local CLIP model.

The image is compared with text prompts. The score is the softmax probability mass on the
DOCUMENT prompts, against prompts for things that also carry text or look paper-like (screens,
book pages, menus, signs) and for common photo subjects.

Pre-condition: open_clip_torch and torch are installed; the first run downloads the model
weights (about 600 MB for ViT-B-16) to the Hugging Face cache.

Example:
    classifier = ClipClassifier()
    classifier.classify(jpegBytes)  # (0.93, "a photo of a paper bill or invoice")
"""

import io

import open_clip
import torch
from PIL import Image

# Tuned on 159 hand-labelled photos (44 documents): at threshold 0.5 these keep 41/44
# documents with 2 false positives. Without the screen prompts, photos of web pages and
# tickets on screens scored as receipts; "on paper" in the document prompts matters too.
DOCUMENT_PROMPTS = [
    "a photo of a printed letter on paper",
    "a photo of a paper bill or invoice",
    "a photo of a paper form",
    "a photo of a paper receipt",
    "a photo of an official paper document",
    "a photo of a medical letter on paper",
    "a photo of a pharmacy label on a medicine box",
]
NON_DOCUMENT_PROMPTS = [
    "a photo of a computer screen",
    "a photo of a laptop screen showing a website",
    "a photo of a monitor showing a web page",
    "a photo of a phone screen",
    "a photo of a ticket on a screen",
    "a photo of an online shop on a screen",
    "a photo of a page in a book",
    "a photo of a travel guidebook",
    "a photo of a magazine or newspaper",
    "a photo of a restaurant menu",
    "a photo of a museum label",
    "a photo of a sign or poster",
    "a photo of a flyer or leaflet",
    "a photo of a brochure",
    "a photo of a price tag",
    "a photo of a greeting card",
    "a photo of a child's drawing",
    "a photo of a whiteboard",
    "a photo of handwritten notes",
    "a photo of a map",
    "a photo of a gravestone",
    "a photo of a statue",
    "a photo of an animal",
    "a photo of an insect",
    "a photo of people",
    "a photo of a building or street",
    "a photo of a car",
    "a photo of a landscape",
    "a photo of clothes",
    "a photo of a t-shirt",
    "a photo of food",
    "a photo of an object on a table",
]


class ClipClassifier:
    """Loads the model once; then scores images."""

    def __init__(self, modelName: str = "ViT-B-16",
                 pretrained: str = "laion2b_s34b_b88k") -> None:
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            modelName, pretrained=pretrained, device=self.device)
        self.model.eval()
        tokenizer = open_clip.get_tokenizer(modelName)
        with torch.no_grad():
            text = self.model.encode_text(
                tokenizer(DOCUMENT_PROMPTS + NON_DOCUMENT_PROMPTS).to(self.device))
        self.textFeatures = text / text.norm(dim=-1, keepdim=True)

    def classify(self, imageBytes: bytes) -> tuple[float, str]:
        """Return (P(document) in 0..1, the single best-matching prompt).

        The prompt is for tuning: it shows what CLIP took a rejected document for.
        Raises OSError if the bytes are not an image.
        """
        image = self.preprocess(Image.open(io.BytesIO(imageBytes)).convert("RGB"))
        with torch.no_grad():
            features = self.model.encode_image(image.unsqueeze(0).to(self.device))
        features = features / features.norm(dim=-1, keepdim=True)
        probs = (100.0 * features @ self.textFeatures.T).softmax(dim=-1)[0]
        prompts = DOCUMENT_PROMPTS + NON_DOCUMENT_PROMPTS
        return float(probs[:len(DOCUMENT_PROMPTS)].sum()), prompts[int(probs.argmax())]

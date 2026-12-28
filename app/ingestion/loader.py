"""
Document and Multimodal Ingestion Loader for TYRION-2.0.
Routes incoming documents, spreadsheets, presentations, and technical images
to the appropriate specialized extractor.
"""

from pathlib import Path
from typing import List, Union

from langchain_core.documents import Document

from app.core.constants import SUPPORTED_FILE_EXTENSIONS
from app.core.logger import get_logger

logger = get_logger()


class DocumentLoader:
    """
    Routes documents and technical images to specialized extractors lazily so
    heavy libraries (pandas, openpyxl, python-docx, python-pptx, pypdfium2, PIL)
    are only imported and kept in memory when that specific format is uploaded.
    """

    def __init__(self):
        self._extractors: dict[str, object] = {}

    def _get_extractor(self, suffix: str):
        if suffix in self._extractors:
            return self._extractors[suffix]

        if suffix == ".pdf":
            from app.ingestion.extractors.pdf_extractor import PdfExtractor
            ext_inst = PdfExtractor()
        elif suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}:
            from app.ingestion.extractors.image_extractor import ImageExtractor
            ext_inst = ImageExtractor()
        elif suffix in {".docx", ".pptx"}:
            from app.ingestion.extractors.office_extractor import OfficeExtractor
            ext_inst = OfficeExtractor()
        elif suffix in {".csv", ".xlsx"}:
            from app.ingestion.extractors.tabular_extractor import TabularExtractor
            ext_inst = TabularExtractor()
        elif suffix in {".txt", ".md"}:
            from app.ingestion.extractors.text_extractor import TextExtractor
            ext_inst = TextExtractor()
        else:
            return None

        self._extractors[suffix] = ext_inst
        return ext_inst

    def load(self, file_path: Union[str, Path]) -> List[Document]:
        """
        Load a document or image file and return extracted LangChain Documents.
        """
        file_path = Path(file_path)
        self._validate(file_path)

        suffix = file_path.suffix.lower()
        extractor = self._get_extractor(suffix)

        if not extractor:
            raise ValueError(f"No extractor registered for file extension: '{suffix}'")

        logger.info(f"Loading '{file_path.name}' using {extractor.__class__.__name__}")
        documents = extractor.extract(file_path)

        # Validate extracted content
        if not documents:
            raise ValueError(f"Extractor returned 0 documents for file: {file_path.name}")

        logger.success(f"Loaded {len(documents)} document(s) from '{file_path.name}'.")
        return documents

    def _validate(self, file_path: Path):
        """
        Validate file existence and extension support.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File does not exist: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Path is not a regular file: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_FILE_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{suffix}'. "
                f"Supported formats: {', '.join(sorted(SUPPORTED_FILE_EXTENSIONS))}"
            )

import numpy as np


USER_ID = np.random.randint(10, 100000)
SESSION_ID = np.random.randint(10, 100000)
from settings import COHERE_API_KEY

COHERE_API_KEY_TEXT = COHERE_API_KEY
COHERE_API_KEY_IMAGES = COHERE_API_KEY
COHERE_API_KEY_TABLES = COHERE_API_KEY


pdf_mapping = {
    "Hyundai Exter": "hyundai_exter.pdf",
    "Hyundai Verna": "Next_Gen_Verna.pdf",
    "Tata Nexon": "nexon-owner-manual-2022.pdf",
    "Tata Punch": "punch-bsvi-09-09-21.pdf",
}

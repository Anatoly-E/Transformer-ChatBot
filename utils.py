import logging
from datetime import datetime

def setup_logging():
    """Настройка логирования"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'chatbot_{datetime.now():%Y%m%d_%H%M%S}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def validate_input(text, max_length=500):
    """Валидация входного текста"""
    if not text or not text.strip():
        return False, "Текст не может быть пустым"
    if len(text) > max_length:
        return False, f"Текст слишком длинный (максимум {max_length} символов)"
    return True, ""
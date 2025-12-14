"""
Скрипт для скачивания и подготовки данных
"""
import sys
from pathlib import Path

# Добавляем src в путь
sys.path.append(str(Path(__file__).parent.parent))

from src.data_loader import CornellDataLoader
import yaml

def main():
    # Загрузка конфигурации
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Загрузка данных
    loader = CornellDataLoader(config)
    dialogues = loader.load_and_preprocess()
    
    print(f"\n✅ Подготовлено {len(dialogues)} диалогов")
    print("\nПример диалога:")
    if dialogues:
        print(f"Вопрос: {dialogues[0]['question']}")
        print(f"Ответ: {dialogues[0]['answer']}")

if __name__ == "__main__":
    main()
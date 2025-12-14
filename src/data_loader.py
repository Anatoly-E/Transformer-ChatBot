"""
Загрузка и обработка Cornell Movie Dialogs dataset
"""
import pandas as pd
import os
import re
from pathlib import Path
import pickle
from tqdm import tqdm

class CornellDataLoader:
    def __init__(self, config):
        self.config = config
        self.data_dir = Path(config['paths']['data_dir'])
        self.processed_dir = Path(config['paths']['processed_dir'])
        
    def download_cornell_data(self):
        """Скачивание датасета (если нет локально)"""
        # Для реального скачивания нужно добавить код
        # Здесь предполагаем, что данные уже скачаны вручную
        print("ℹ️  Для скачивания Cornell dataset:")
        print("1. Перейдите по ссылке: https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html")
        print("2. Скачайте 'cornell movie-dialogs corpus'")
        print("3. Распакуйте в папку:", self.data_dir)
        
    def load_raw_data(self):
        """Загрузка raw данных Cornell"""
        lines_file = self.data_dir / self.config['paths'].get('movie_lines', 'movie_lines.txt')
        conv_file = self.data_dir / self.config['paths'].get('movie_conversations', 'movie_conversations.txt')
        
        # Чтение файла с репликами
        print("📖 Чтение файла с репликами...")
        lines = {}
        
        with open(lines_file, 'r', encoding='iso-8859-1') as f:
            for line in tqdm(f, desc="Processing lines"):
                parts = line.split(" +++$+++ ")
                if len(parts) >= 5:
                    line_id = parts[0]
                    text = parts[4].strip()
                    lines[line_id] = text
        
        # Чтение файла с диалогами
        print("📖 Чтение файла с диалогами...")
        conversations = []
        
        with open(conv_file, 'r', encoding='iso-8859-1') as f:
            for line in tqdm(f, desc="Processing conversations"):
                parts = line.split(" +++$+++ ")
                if len(parts) >= 4:
                    # Формат: ['L1045', "['L194', 'L195', 'L196', 'L197']"]
                    line_ids = eval(parts[3])  # Список ID реплик
                    conversations.append(line_ids)
        
        return lines, conversations
    
    def create_dialogues(self, lines, conversations, max_dialogues=5000):
        """Создание пар вопрос-ответ из диалогов"""
        dialogues = []
        
        print("🔗 Формирование пар вопрос-ответ...")
        for conv in tqdm(conversations[:max_dialogues], desc="Creating dialogues"):
            # Проходим по диалогу, создавая пары последовательных реплик
            for i in range(len(conv) - 1):
                question_id = conv[i]
                answer_id = conv[i + 1]
                
                if question_id in lines and answer_id in lines:
                    question = lines[question_id]
                    answer = lines[answer_id]
                    
                    # Очистка текста
                    question = self.clean_text(question)
                    answer = self.clean_text(answer)
                    
                    # Проверка минимальной длины
                    if len(question.split()) >= 2 and len(answer.split()) >= 2:
                        dialogues.append({
                            'question': question,
                            'answer': answer,
                            'question_id': question_id,
                            'answer_id': answer_id
                        })
        
        return dialogues
    
    def clean_text(self, text):
        """Очистка текста"""
        # Удаление специальных символов
        text = re.sub(r'\[.*?\]', '', text)  # удаление [scene], [music] и т.д.
        text = re.sub(r'\(.*?\)', '', text)  # удаление (laughter), (sighs)
        text = re.sub(r'<.*?>', '', text)    # удаление HTML тегов
        
        # Замена сокращений
        replacements = {
            "i'm": "i am",
            "don't": "do not",
            "can't": "cannot",
            "won't": "will not",
            "it's": "it is",
            "that's": "that is",
            "'ll": " will",
            "'ve": " have",
            "'re": " are",
            "'d": " would"
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        # Удаление лишних пробелов
        text = ' '.join(text.split())
        
        return text.strip()
    
    def load_and_preprocess(self, save_processed=True):
        """Полная загрузка и предобработка данных"""
        # Проверка наличия данных
        if not self.data_dir.exists():
            print("❌ Папка с данными не найдена!")
            self.download_cornell_data()
            return []
        
        # Загрузка raw данных
        lines, conversations = self.load_raw_data()
        
        # Создание диалогов
        dialogues = self.create_dialogues(lines, conversations)
        
        # Сохранение обработанных данных
        if save_processed:
            processed_file = self.processed_dir / "dialogues.pkl"
            with open(processed_file, 'wb') as f:
                pickle.dump(dialogues, f)
            print(f"✅ Сохранено {len(dialogues)} диалогов в {processed_file}")
        
        return dialogues
    
    def load_processed_data(self):
        """Загрузка уже обработанных данных"""
        processed_file = self.processed_dir / "dialogues.pkl"
        
        if processed_file.exists():
            with open(processed_file, 'rb') as f:
                dialogues = pickle.load(f)
            print(f"📂 Загружено {len(dialogues)} диалогов из кэша")
            return dialogues
        else:
            print("ℹ️  Обработанные данные не найдены, запустите предобработку")
            return []
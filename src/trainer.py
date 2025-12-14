"""
Класс для обучения модели
"""
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_scheduler
)
from tqdm import tqdm
import os

from .dataset import DialogueDataset, Collator

class ChatBotTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Инициализация тренера на устройстве: {self.device}")
        
        # Загрузка токенизатора
        print(f"Загрузка токенизатора: {config['model']['pretrained_name']}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            config['model']['pretrained_name']
        )
        
        # Установка pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Загрузка модели
        print(f"Загрузка модели: {config['model']['pretrained_name']}")
        self.model = AutoModelForCausalLM.from_pretrained(
            config['model']['pretrained_name']
        )
        self.model.to(self.device)
        print(f"Модель загружена и перемещена на {self.device}")
        
    def create_dataloader(self, dialogues, batch_size=4, shuffle=True):
        """Создание DataLoader"""
        if not dialogues:
            raise ValueError("Нет данных для создания DataLoader")
            
        print(f"Создание датасета из {len(dialogues)} диалогов...")
        dataset = DialogueDataset(
            dialogues,
            self.tokenizer,
            max_length=self.config['training']['max_length']
        )
        
        collator = Collator(self.tokenizer)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collator
        )
        
        return dataloader
    
    def train(self, dialogues, val_split=0.1):
        """Обучение модели"""
        if not dialogues:
            print("❌ Нет данных для обучения")
            return
            
        print(f"🚀 Начало обучения на {len(dialogues)} диалогах")
        print(f"📊 Размер батча: {self.config['training']['batch_size']}")
        print(f"📈 Эпохи: {self.config['training']['epochs']}")
        print(f"⚙️  Устройство: {self.device}")
        
        # Разделение на train/val
        split_idx = int(len(dialogues) * (1 - val_split))
        train_dialogues = dialogues[:split_idx]
        val_dialogues = dialogues[split_idx:]
        
        print(f"📚 Train диалогов: {len(train_dialogues)}")
        print(f"📚 Val диалогов: {len(val_dialogues)}")
        
        try:
            train_loader = self.create_dataloader(
                train_dialogues,
                batch_size=self.config['training']['batch_size'],
                shuffle=True
            )
            
            val_loader = self.create_dataloader(
                val_dialogues,
                batch_size=self.config['training']['batch_size'],
                shuffle=False
            )
        except Exception as e:
            print(f"❌ Ошибка при создании DataLoader: {e}")
            return
        
        # Оптимизатор
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['training']['learning_rate']
        )
        
        # Scheduler
        num_training_steps = len(train_loader) * self.config['training']['epochs']
        warmup_steps = min(self.config['training']['warmup_steps'], num_training_steps // 10)
        
        scheduler = get_scheduler(
            "linear",
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
        
        # Обучение
        self.model.train()
        
        for epoch in range(self.config['training']['epochs']):
            print(f"\n{'='*50}")
            print(f"📚 Эпоха {epoch + 1}/{self.config['training']['epochs']}")
            print(f"{'='*50}")
            
            # Train loop
            train_loss = 0
            progress_bar = tqdm(train_loader, desc="Training")
            
            for batch_idx, batch in enumerate(progress_bar):
                if batch is None:
                    continue
                    
                # Перемещение на устройство
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                try:
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    
                    loss = outputs.loss
                    train_loss += loss.item()
                    
                    # Backward pass
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    
                    # Обновление progress bar
                    progress_bar.set_postfix({
                        "loss": f"{loss.item():.4f}",
                        "batch": f"{batch_idx+1}/{len(train_loader)}"
                    })
                    
                except Exception as e:
                    print(f"❌ Ошибка при обучении батча {batch_idx}: {e}")
                    continue
            
            # Валидация
            val_loss = self.evaluate(val_loader)
            
            avg_train_loss = train_loss / len(train_loader)
            print(f"\n✅ Результаты эпохи {epoch + 1}:")
            print(f"   Train Loss: {avg_train_loss:.4f}")
            print(f"   Val Loss: {val_loss:.4f}")
        
        print("\n🎉 Обучение завершено!")
    
    def evaluate(self, dataloader):
        """Оценка модели"""
        if not dataloader:
            return 0.0
            
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation"):
                if batch is None:
                    continue
                    
                try:
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    
                    total_loss += outputs.loss.item()
                except Exception as e:
                    print(f"❌ Ошибка при валидации: {e}")
                    continue
        
        self.model.train()
        return total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    
    def save_model(self, path):
        """Сохранение модели"""
        print(f"💾 Сохранение модели в {path}...")
        
        # Создание директории если не существует
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"✅ Модель сохранена в {path}")
    
    def generate_response(self, user_input):
        """Генерация ответа (для тестирования)"""
        self.model.eval()
        
        prompt = f"Human: {user_input}\nAssistant:"
        
        inputs = self.tokenizer(
            prompt,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=100
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=150,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        ).strip()
        
        return response
#!/usr/bin/env python3
"""
Минимальный рабочий чат-бот без сложной структуры
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class SimpleChatBot:
    def __init__(self, model_name="microsoft/DialoGPT-small"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Устройство: {self.device}")
        
        # Загрузка токенизатора
        print(f"Загрузка модели {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Устанавливаем pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Загрузка модели
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        print("✅ Модель готова к использованию")
    
    def generate_response(self, user_input, max_length=100, temperature=0.7):
        """Генерация ответа"""
        # Форматируем промпт
        prompt = f"Human: {user_input}\nAssistant:"
        
        # Токенизация
        inputs = self.tokenizer(
            prompt,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=200
        ).to(self.device)
        
        # Генерация
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=max_length + inputs['input_ids'].shape[1],
                temperature=temperature,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Декодирование
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        ).strip()
        
        return response
    
    def chat(self):
        """Интерактивный чат"""
        print("\n" + "=" * 50)
        print("🤖 Простой чат-бот")
        print("=" * 50)
        print("Напишите 'выход' для завершения")
        print("-" * 50)
        
        while True:
            try:
                user_input = input("\n👤 Вы: ").strip()
                
                if user_input.lower() in ['выход', 'exit', 'quit', 'q']:
                    print("👋 До свидания!")
                    break
                
                if not user_input:
                    continue
                
                print("🤖 Бот думает...", end='', flush=True)
                response = self.generate_response(user_input)
                print("\r" + " " * 30, end='\r')  # Очищаем строку
                print(f"🤖 Бот: {response}")
                
            except KeyboardInterrupt:
                print("\n\n👋 Завершение работы...")
                break
            except Exception as e:
                print(f"\n❌ Ошибка: {e}")
                print("Попробуйте еще раз")

def test_bot():
    """Простая тестовая функция"""
    bot = SimpleChatBot()
    
    print("\n🧪 Тестовый режим:")
    test_phrases = [
        "Hello! How are you?",
        "Tell me something interesting",
        "What can you do?",
        "Why is the sky blue?"
    ]
    
    for phrase in test_phrases:
        print(f"\n[User]: {phrase}")
        response = bot.generate_response(phrase, max_length=80)
        print(f"[Bot]: {response}")
        print("-" * 40)

if __name__ == "__main__":
    # Спрашиваем, нужен ли тестовый режим
    choice = input("Запустить тестовый режим? (y/n): ").strip().lower()
    
    bot = SimpleChatBot()
    
    if choice == 'y':
        test_bot()
    
    # Запуск интерактивного чата
    bot.chat()
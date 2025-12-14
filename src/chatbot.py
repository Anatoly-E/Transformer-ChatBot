"""
Класс для инференса и генерации ответов
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class ChatBot:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        print(f"Инициализация чат-бота на устройстве: {self.device}")
        
    def load_pretrained_model(self):
        """Загрузка предобученной модели"""
        model_name = self.config['model']['pretrained_name']
        
        print(f"🤖 Загрузка модели: {model_name}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Критически важно: устанавливаем pad_token
            if self.tokenizer.pad_token is None:
                if self.tokenizer.eos_token is not None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                else:
                    # Если нет eos_token, создаем специальный
                    self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
            
            # Если добавили новый токен, нужно изменить размер эмбеддингов
            if self.tokenizer.pad_token == '[PAD]':
                self.model.resize_token_embeddings(len(self.tokenizer))
            
            self.model.to(self.device)
            self.model.eval()
            
            print("✅ Модель загружена")
            print(f"   Pad token: {self.tokenizer.pad_token}")
            print(f"   EOS token: {self.tokenizer.eos_token}")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка при загрузке модели: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def load_custom_model(self, model_path):
        """Загрузка кастомной модели"""
        print(f"🤖 Загрузка кастомной модели: {model_path}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model = AutoModelForCausalLM.from_pretrained(model_path)
            self.model.to(self.device)
            self.model.eval()
            
            print("✅ Кастомная модель загружена")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка при загрузке модели: {e}")
            print("Пробуем загрузить предобученную модель...")
            return self.load_pretrained_model()
    
    def generate_response(self, user_input, context=None):
        """Генерация ответа"""
        if self.model is None or self.tokenizer is None:
            print("❌ Модель не загружена!")
            return "Модель не загружена. Пожалуйста, загрузите модель сначала."
        
        # Форматирование входного текста
        if context:
            prompt = f"{context}\nHuman: {user_input}\nAssistant:"
        else:
            prompt = f"Human: {user_input}\nAssistant:"
        
        try:
            # Правильная токенизация
            inputs = self.tokenizer(
                prompt,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=self.config['generation']['max_length']
            ).to(self.device)
            
            # Генерация
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_length=min(self.config['generation']['max_length'] + inputs['input_ids'].shape[1], 200),
                    temperature=self.config['generation']['temperature'],
                    top_p=self.config['generation']['top_p'],
                    top_k=self.config['generation']['top_k'],
                    repetition_penalty=self.config['generation']['repetition_penalty'],
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    no_repeat_ngram_size=2
                )
            
            # Декодирование
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            # Очистка ответа
            response = response.split('\n')[0].strip()
            if response.endswith(('Human:', 'Assistant:', 'Human', 'Assistant')):
                response = response.rsplit(':', 1)[0].strip()
            
            return response if response else "Извините, не могу сгенерировать ответ."
            
        except Exception as e:
            print(f"❌ Ошибка при генерации: {e}")
            import traceback
            traceback.print_exc()
            return "Извините, произошла ошибка при генерации ответа."
    
    def interactive_chat(self):
        """Интерактивный режим чата"""
        if self.model is None:
            print("❌ Модель не загружена!")
            if not self.load_pretrained_model():
                return
        
        print("\n" + "=" * 50)
        print("💬 Режим чата активирован")
        print("Команды:")
        print("  'выход', 'quit', 'exit' - завершить")
        print("  'сброс', 'reset' - очистить контекст")
        print("=" * 50 + "\n")
        
        context = ""
        
        while True:
            try:
                user_input = input("👤 Вы: ").strip()
                
                if not user_input:
                    continue
                    
                if user_input.lower() in ['выход', 'quit', 'exit', 'q']:
                    print("👋 До свидания!")
                    break
                
                elif user_input.lower() in ['сброс', 'reset', 'clear']:
                    context = ""
                    print("🔄 Контекст сброшен")
                    continue
                
                # Генерация ответа
                print("🤖 Бот думает...", end='', flush=True)
                response = self.generate_response(user_input, context)
                
                # Обновление контекста
                context += f"Human: {user_input}\nAssistant: {response}\n"
                
                # Ограничение контекста
                lines = context.strip().split('\n')
                if len(lines) > 6:  # Храним последние 3 пары Q-A
                    context = '\n'.join(lines[-6:]) + '\n'
                
                print("\r" + " " * 30, end='\r')  # Очистка строки
                print(f"🤖 Бот: {response}")
                
            except KeyboardInterrupt:
                print("\n👋 Завершение работы...")
                break
            except Exception as e:
                print(f"\n❌ Ошибка: {e}")
                print("Попробуйте еще раз")
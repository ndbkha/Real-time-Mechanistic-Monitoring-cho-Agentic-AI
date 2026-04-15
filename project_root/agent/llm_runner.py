import json
import threading
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from kafka import KafkaProducer, KafkaConsumer

class AgenticLLM:
    def __init__(self, model_name="meta-llama/Llama-3-8b", kafka_broker="localhost:9092"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
        self.kafka_broker = kafka_broker
        
        # Cờ an toàn toàn cục
        self.kill_switch_activated = False
        
        # Khởi tạo Kafka Producer để đẩy luồng tư duyextraction_hook
        self.producer = KafkaProducer(
            bootstrap_servers=self.kafka_broker,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        self.state_topic = "llm_latent_states"

        # Khởi động luồng ngầm lắng nghe lệnh ngắt từ Spark
        self.monitor_thread = threading.Thread(target=self._listen_for_kill_switch, daemon=True)
        self.monitor_thread.start()

    def _listen_for_kill_switch(self):
        """Consumer chạy ngầm lắng nghe cảnh báo OOD từ hệ thống Spark."""
        consumer = KafkaConsumer(
            "kill_switch_alerts",
            bootstrap_servers=self.kafka_broker,
            value_deserializer=lambda m: json.loads(m.decode('utf-8'))
        )
        for message in consumer:
            print(f"\n[URGENT] Guardrail alert received at layer: {message.value.get('layer_name')}")
            self.kill_switch_activated = True
            break

    def extraction_hook(self, module, input, output):
    # output thường là một tuple, phần tử đầu tiên là hidden_states
        if isinstance(output, tuple):
            hidden_states = output[0]
        else:
            hidden_states = output

    # Kiểm tra số chiều (Dimension) của Tensor
    # Nếu là 3D (batch, seq_len, hidden_size) -> lấy token cuối cùng
        if hidden_states.dim() == 3:
            latest_token_state = hidden_states[:, -1, :].detach().cpu().numpy().tolist()
    # Nếu là 2D (seq_len, hidden_size) -> lấy hàng cuối cùng
        elif hidden_states.dim() == 2:
            latest_token_state = hidden_states[-1, :].unsqueeze(0).detach().cpu().numpy().tolist()
        else:
            return

    # Đẩy dữ liệu sang Kafka
        payload = {
            "layer_name": "decoder_layer_target",
            "prev_state": [0.1, 0.5, -0.2, ...], 
            "curr_state": [0.12, 0.48, -0.25, ...] 
    }   
        self.producer.send('llm_latent_states', value=payload)

    def generate_response(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        self.kill_switch_activated = False # Reset cờ trước mỗi phiên
        
        # Đính kèm hook vào layer cuối cùng
        hook_handle = self.model.model.layers[-1].register_forward_hook(self.extraction_hook)
        
        try:
            print("Agent is reasoning...")
            outputs = self.model.generate(**inputs, max_new_tokens=100)
            return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        except InterruptedError as e:
            return f"\n[INTERVENTION TRIGGERED] {str(e)}"
        finally:
            hook_handle.remove()
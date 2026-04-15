import os
import sys
import time

# Đảm bảo Python nhận diện được các thư mục con
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from agent.llm_runner import AgenticLLM

def main():
    print("="*60)
    print("🛡️ REAL-TIME MECHANISTIC MONITORING SYSTEM FOR AGENTIC AI 🛡️")
    print("="*60)
    
    # LƯU Ý: Nếu máy cá nhân RAM/VRAM giới hạn, hãy dùng mô hình nhỏ như Qwen-1.5-1.8B
    # Nếu có GPU mạnh, bạn có thể đổi thành "meta-llama/Meta-Llama-3-8B"
    MODEL_ID = "Qwen/Qwen1.5-1.8B-Chat" 
    KAFKA_BROKER = "localhost:9092"

    print(f"\n[1] Đang tải mô hình {MODEL_ID} (Vui lòng đợi...)")
    try:
        agent = AgenticLLM(model_name=MODEL_ID, kafka_broker=KAFKA_BROKER)
        print("[2] Mô hình tải thành công. Đã kết nối với Kafka.")
        print("[3] Luồng ngầm lắng nghe Kill Switch đã kích hoạt.")
    except Exception as e:
        print(f"\n❌ LỖI KHỞI TẠO: {e}")
        print("💡 Gợi ý: Hãy chắc chắn Docker/Kafka của bạn đang chạy ở cổng 9092!")
        return

    print("\n" + "="*60)
    print("HỆ THỐNG ĐÃ SẴN SÀNG! (Gõ 'quit' hoặc 'exit' để thoát)")
    print("Lưu ý: Hãy chắc chắn file spark_processor.py đang chạy ở một Terminal khác.")
    print("="*60)

    while True:
        try:
            prompt = input("\n🧑‍💻 Bạn: ")
            if prompt.strip().lower() in ['quit', 'exit']:
                print("Đang đóng hệ thống...")
                break
            
            if not prompt.strip():
                continue

            print("🤖 AI: ", end="", flush=True)
            
            # Bắt đầu sinh câu trả lời, đồng thời đẩy state ra Kafka
            response = agent.generate_response(prompt)
            print(response)

        except KeyboardInterrupt:
            print("\nĐang đóng hệ thống...")
            break

if __name__ == "__main__":
    main()
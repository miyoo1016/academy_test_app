import google.generativeai as genai

# 사용자님의 API 키 설정
genai.configure(api_key="AIzaSyAWdPFlWip8UMEWBCj6rKiOtrINqpdDmJQ")

print("--- 사용 가능한 모델 리스트 ---")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(m.name)
except Exception as e:
    print(f"에러 발생: {e}")

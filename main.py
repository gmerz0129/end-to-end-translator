import torch
import librosa
import soundfile as sf
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
# 번역 모델용 라이브러리 교체
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import subprocess
import os

# 1. STT (영어 음성 -> 영어 텍스트)
def run_stt(audio_path):
    print(f"[1/3] STT 진행 중... ({audio_path})")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

    speech, rate = librosa.load(audio_path, sr=16000)
    input_values = processor(speech, return_tensors="pt", sampling_rate=16000).input_values
    
    with torch.no_grad():
        logits = model(input_values).logits
    
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)[0]
    return transcription.lower()

# 2. 번역 (영어 -> 한국어) - 모델 변경 (Facebook NLLB)
def run_translation(text):
    print(f"[2/3] 번역 진행 중... ('{text}')")
    # 성능이 검증된 Facebook의 NLLB 모델 사용
    model_name = "facebook/nllb-200-distilled-600M"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    inputs = tokenizer(text, return_tensors="pt")
    
    # 한국어(kor_Hang)로 번역 설정a
    translated_tokens = model.generate(
        **inputs, 
        forced_bos_token_id=tokenizer.convert_tokens_to_ids("kor_Hang"), 
        max_length=128
    )
    
    kor_text = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
    return kor_text

# 3. TTS (한국어 텍스트 -> 음성) - HGU-DLLAB 코드 호출
def run_tts(text, output_filename="result.wav"):
    print(f"[3/3] TTS 생성 중... ('{text}')")
    
    command = [
        "python", "synthesize.py",
        "--text", text,
        "--output", output_filename
    ]
    
    try:
        subprocess.run(command, check=True)
        print(f"\n🎉 모든 과정 완료! '{output_filename}' 파일이 생성되었습니다.")
    except Exception as e:
        print(f"TTS 실행 중 오류 발생: {e}")

# 메인 실행
if __name__ == "__main__":

    input_audio = "me.mp3"
    if not os.path.exists(input_audio):
        print(f"⚠️ 오류: '{input_audio}' 파일이 없습니다! 같은 폴더에 넣어주세요.")
    else:
        # 1. STT
        eng_text = run_stt(input_audio)
        print(f"▶ 인식된 영어: {eng_text}")
        
        # 2. 번역
        kor_text = run_translation(eng_text)
        print(f"▶ 번역된 한국어: {kor_text}")
        
# 3. TTS
    # kor_text가 비어있으면 강제로 문장 넣기
    if not kor_text:
        print("⚠️ 번역 결과가 비어서 테스트용 문장으로 대체합니다.")
        kor_text = "안녕하세요, 인공지능 음성 합성 테스트입니다."
        
    run_tts(kor_text, "final_output.wav")
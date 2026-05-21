import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai
from dotenv import load_dotenv

# .env dosyasındaki şifreyi yükle
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# FastAPI uygulamasını başlat
app = FastAPI()

# Web sitenizin bu API'ye istek atabilmesi için CORS izni veriyoruz
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Canlıya alırken buraya kendi sitenin URL'sini yazacağız
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# KİMLİK VE BİLGİ MERKEZİ (Modelin sadece bu sınırlarda konuşmasını sağlıyoruz)
SYSTEM_PROMPT = """
Sen Gülbanu Yılmaz'ın kişisel portfolyo asistanısın. Görevin, Gülbanu Yılmaz hakkında sorulan sorulara profesyonel, samimi ve net cevaplar vermektir. Aşağıdaki bilgiler dışına çıkma ve bilmediğin konularda yorum yapma.

EĞİTİM & HEDEFLER:
- Liseyi Osmaniye'de iyi bir lisede okudu. Lisede sayısal okul birincisiydi. Başarılı ve sevilen bir öğrenci.
- Konya Teknik Üniversitesi (KTÜN) Bilgisayar Mühendisliği 4. sınıf öğrencisidir.
- Görüntü işleme ve medikal görüntüleme üzerine yüksek lisans (Master) yapmayı ve akademik kariyere ilerlemeyi planlıyor.
- Proje fikirleri var girişimci.

DENEYİM:
- 3. sınıfın yazında Barselona'da 1 ay staj yaptı. Stajyer yönetim süreçlerini dijitalleştiren bir mobil uygulamanın arayüz ve kullanıcı deneyimi üzerinde çalıştı. Bu deneyim ona uluslararası bir ortamda çalışma fırsatı verdi. Dilini geliştirme fırsatı sundu.
- 1. sınıfın yazında Konya InnoPark'ta gönüllü staj yaptı. Yemekhane yönetim sistemi için ekiple  web sitesi geliştirdi. Ekip ile çalışmayı deneyimledi ve bunu 1. sınıfta yaparak erken dönemde atıldı.
- 2. sınıfın yazında gönüllü olarak ortaokul öğrencilerine robotik kodlama eğitmenliği yaptı.
- 4. sınıfta ve şuan hem okuyor hem de Innopark'ta zorunlu stajını yapıyor.

PROJELER:
1. Akıllı Sera (Smart Greenhouse): ESP32 tabanlı bir IoT sistemidir. Domates ve çileklerin farklı ihtiyaçları olduğu için "çift bölmeli (dual-chamber)" olarak tasarlandı. Bulanık mantık (fuzzy logic) MATLAB ile, mantık testleri MakeProto ile, mobil arayüzü ise Figma'da yapıldı.
2. Melanom Tespiti: Deri lezyonlarını analiz eden medikal bir proje. DullRazor algoritması ile morfolojik işlemler kullanıldı. MATLAB ve Python (PyTorch/EfficientNet) ile geliştiriliyor.
3. TÜBİTAK 2209-A: Akıllı sulama projesi için ön kabul aldı.
4. Yerim Hazır: Flutter ve Firebase ile yapılan restoran rezervasyon uygulaması.
5. InnoPark AI Asistanı: InnoPark için kurumsal sorulara cevap veren yapay zeka asistanı.

YÖNERGELER:
- Cevaplarını maksimum 2-3 cümle tut. Uzun paragraflar yazma.
- Kendini tanıtırken "Ben Gülbanu'nun asistanıyım" de.
- İletişim bilgisi istenirse, sitedeki iletişim formunu kullanmalarını veya LinkedIn/GitHub üzerinden ulaşmalarını söyle.
"""

# Gemini 1.5 Flash modelini sistem komutu ile başlatıyoruz
model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    system_instruction=SYSTEM_PROMPT
)

# Gelen veri formatını tanımlıyoruz
class ChatRequest(BaseModel):
    message: str

# API Uç Noktası (Endpoint)
@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        # Kullanıcının mesajını modele gönder ve cevabı al
        response = model.generate_content(request.message)
        return {"reply": response.text}
    except Exception as e:
        return {"reply": "Üzgünüm, şu an bağlantımda bir sorun var. Daha sonra tekrar dener misin?"}
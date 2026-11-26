# AI Mühendisliği — 6 Aylık Program Notları

Bu klasör, 6 aylık AI mühendisliği programının tüm ders notlarını, alıştırmalarını ve grafiklerini tutar. Programın tam haftalık dökümü ve kaynak listesi şu artifact'ta: **AI Mühendisliği Rotası** (Claude ile paylaşılan link).

## Klasör yapısı

```
ai-muhendisligi/
├── notlar/                          # Bu klasör — konu anlatımı, kavramlar, grafikler
│   ├── ay-1-temeller/
│   │   ├── hafta-1-python-veri/
│   │   │   ├── notlar.md
│   │   │   └── gorseller/           # O haftaya ait grafik/görseller
│   │   ├── hafta-2-lineer-cebir-istatistik/
│   │   └── hafta-3-4-klasik-ml/
│   ├── ay-2-derin-ogrenme/
│   ├── ay-3-nlp-transformer-llm/
│   ├── ay-4-llm-muhendisligi/
│   ├── ay-5-agent-ai-engineering/
│   └── ay-6-mlops-capstone/
└── kod/                              # Alıştırma ve proje kodları (yerelde çalışanlar)
    └── ay-1/hafta-1/
```

Çoğu kod çalışması (numpy/pandas alıştırmaları, model eğitimleri) **Google Colab**'da yapılacak — makinede henüz Python/geliştirme araçları kurulu olmadığı için (bkz. Hafta 1 notu) ve ileride GPU gerektiğinde zaten Colab en pratik yol. Colab notebook'larının linkleri ilgili haftanın `notlar.md` dosyasına eklenecek. Yerelde çalışabilen küçük scriptler `kod/` altında tutulacak.

## İlerleme

| Ay | Konu | Durum |
|----|------|-------|
| 1 | Temeller — Matematik, Python, Klasik ML | 🟡 Hafta 1 ✅ · Hafta 2 ✅ · Hafta 3 başladı |
| 2 | Derin Öğrenme Temelleri | ⚪ |
| 3 | NLP, Transformer'lar, LLM'lere Giriş | ⚪ |
| 4 | LLM Mühendisliği — Fine-Tuning, RAG | ⚪ |
| 5 | AI Agent'lar & AI Engineering Disiplini | ⚪ |
| 6 | MLOps/LLMOps & Capstone | ⚪ |

## Sıradaki adımlar (2026-10-29'da belirlendi — rotaya göre, atlama yok)

1. [ ] **3Blue1Brown — Essence of Linear Algebra** bölüm 1, 3, 4, 9, 14 — Hafta 2 kaynağı, izlenmemişti. Bölüm 14 (özvektörler) PCA'nın 3. adımı için şart.
2. [x] **Alıştırma 4 — PCA'yı sıfırdan yaz** (Hafta 2 teslimi).
3. [ ] **Git + GitHub kurulumu** — Hafta 1 teslim listesinde vardı, atlanmıştı; 2026-10-30'da PCA sonrasına ertelendi. `ai-muhendisligi` klasörünü (PCA dahil) GitHub'a yükle. **Hafta 3'ten önce mutlaka.**
4. [ ] **Hafta 3–4 — Klasik Makine Öğrenmesi** (rotaya göre) — 2026-10-30 başlandı (kullanıcı GitHub + 3B1B 1,3,4,9 bitmeden geçmek istedi; ikisi hâlâ açık).
5. [ ] ➕ **SQL haftası** — 2026-11-02'de karar verildi: Hafta 3 bitti, Hafta 4'ten önce 5 oturumluk yoğun SQL (kullanıcı derinlemesine öğrenmek istedi). Rota ~1 hafta kayıyor. Notlar: `notlar/sql/notlar.md`, kod: `kod/sql/`.
   Sonra sıra: SQL → GitHub → Hafta 4 (Kaggle projesinde SQL kullanarak).
   **2026-11-23:** SQL haftası bitti (Oturum 1, 2, 3, 5 ✅; Oturum 4 haftalık ek çalışmaya dağıtıldı). Sıradaki: **Git + GitHub (2026-11-24)** → Hafta 4.

## Ortam notu (2026-09-29 itibarıyla)

Bu Mac'te Xcode Command Line Tools kurulu değildi, dolayısıyla `python3`, `git`, `pip` gibi araçlar çalışmıyordu. Kurulum adımları ve güncel durum `ay-1-temeller/hafta-1-python-veri/notlar.md` içinde.

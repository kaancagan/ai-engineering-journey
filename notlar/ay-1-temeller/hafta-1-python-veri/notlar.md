# Hafta 1 — Ortam Kurulumu & Python/Veri Temelleri

**Hedef:** Çalışacağın ortamı ayağa kaldırmak, NumPy ile vektörleştirilmiş düşünmeye başlamak, Pandas ile temel veri okuma/filtreleme/gruplama yapabilmek.

---

## 0. Ortam durumu (önemli)

Bu Mac'te henüz **Xcode Command Line Tools** kurulu değil. Bunun sonucu olarak `python3`, `git`, `pip` gibi hiçbir komut satırı aracı çalışmıyor — hepsi arka planda bu araçlara bağımlı. Onun için iki paralel yol izliyoruz:

1. **Bugünden itibaren asıl çalışma ortamı: Google Colab.** Tarayıcıda `colab.research.google.com` adresine git, Google hesabınla gir. Kurulum sıfır, ücretsiz GPU var (ileride derin öğrenmede işine yarayacak), ve zaten fast.ai gibi kurslar da bunu öneriyor. Bugünkü alıştırmaları orada yapacağız.
2. **Paralelde yerel ortamı da kuralım** ki ileride (Ay 6'da FastAPI/Docker gibi işler için, ya da sadece rahat çalışmak için) hazır olsun. Bunun ilk adımı senin çalıştırman gereken, GUI açılımı gerektiren bir komut — ben terminalden tetikleyemiyorum. Aşağıdaki adımı istediğin zaman (şimdi ya da bu hafta içinde) yapabilirsin:

```
! xcode-select --install
```

Bunu Claude Code'a `!` ile başlayarak yazınca senin oturumunda çalışır, bir kurulum penceresi açılır, "Install" de, lisansı kabul et, indirme biter (10-20 dk sürebilir, internet hızına göre değişir). Bittiğinde bana haber ver, devamını (Homebrew + Python) birlikte kurarız. **Bu, seni bloklamıyor** — Colab'da derse hemen başlayabiliriz.

---

## 1. NumPy — neden var, ne işe yarar

Python'da düz `for` döngüsüyle milyonlarca sayı üzerinde işlem yapmak yavaştır (Python yorumlayıcısı her adımda tip kontrolü falan yapar). NumPy, sayıları C seviyesinde, bitişik bloklar halinde tutar ve işlemleri "vektörleştirilmiş" (vectorized) şekilde, döngü yazmadan yapmanı sağlar — hem çok daha hızlı hem daha az kod.

```python
import numpy as np

# Kötü (yavaş): saf Python döngüsü
sonuc = []
for x in liste:
    sonuc.append(x * 2)

# İyi (hızlı): vektörleştirilmiş NumPy
arr = np.array(liste)
sonuc = arr * 2
```

### Temel kavramlar
- **`shape`**: dizinin boyutları, örn. `(3, 4)` = 3 satır, 4 sütun.
- **`dtype`**: içindeki sayıların tipi (`int64`, `float32`, ...). ML'de `float32` çok sık görürsün — bellek/hız için.
- **Broadcasting**: farklı şekildeki dizileri, uygun koşullarda otomatik "genişleterek" birlikte işleme sokma kuralı. Aşağıdaki diyagrama bak:

![NumPy Broadcasting](gorseller/numpy-broadcasting.svg)

**Kural (ezberlemeye değer):** iki dizinin şekillerini sağdan sola hizala; her boyutta ya sayılar eşit olmalı ya da biri `1` olmalı (ya da o boyut yoksa). Bu, ileride "bir batch'e aynı bias vektörünü ekleme" gibi işlemlerin temelinde yatıyor — sinir ağlarında sürekli karşına çıkacak.

---

## 2. Pandas — tablo verisiyle çalışmak

Pandas, Excel tablosuna benzer `DataFrame` yapısını Python'a getirir. NumPy sayısal dizilerle uğraşırken, Pandas etiketli, karışık tipte (metin+sayı) tablo verisiyle uğraşır.

```python
import pandas as pd

df = pd.read_csv("veri.csv")
df.head()          # ilk 5 satır
df.info()          # sütun tipleri, eksik veri sayısı
df.describe()      # sayısal sütunlar için istatistik özeti

# Filtreleme
genc_yolcular = df[df["yas"] < 18]

# Gruplama
df.groupby("sinif")["yas"].mean()
```

### Aklında kalması gereken 4 işlem
| İşlem | Ne işe yarar |
|---|---|
| `df["sutun"]` | Tek sütunu seç (Series döner) |
| `df[koşul]` | Satırları filtrele |
| `df.groupby(...)` | Gruplara böl, her grupta hesap yap |
| `df.merge(...)` | İki tabloyu birleştir (SQL JOIN gibi) |

---

## 3. Bugünün alıştırmaları (Colab'da yap)

### Alıştırma 1 — Vektörleştirme neden önemli? (kendi grafiğini üret)

Aşağıdaki kodu Colab'a yapıştır, çalıştır. Kod, aynı işlemi (kare alma) hem saf Python döngüsüyle hem NumPy ile büyüyen veri boyutlarında yapıp süreyi ölçüyor ve bir grafik çiziyor.

```python
import numpy as np
import time
import matplotlib.pyplot as plt

sizes = [10_000, 100_000, 1_000_000, 5_000_000, 10_000_000]
loop_times, vec_times = [], []

for n in sizes:
    data = list(range(n))
    arr = np.array(data)

    t0 = time.perf_counter()
    _ = [x**2 for x in data]
    loop_times.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    _ = arr ** 2
    vec_times.append(time.perf_counter() - t0)

plt.figure(figsize=(7,4.5))
plt.plot(sizes, loop_times, marker="o", label="Saf Python döngüsü")
plt.plot(sizes, vec_times, marker="o", label="NumPy (vektörleştirilmiş)")
plt.xlabel("Eleman sayısı")
plt.ylabel("Süre (saniye)")
plt.title("Döngü vs Vektörleştirme: Kare Alma İşlemi")
plt.legend()
plt.yscale("log")
plt.grid(alpha=0.3)
plt.savefig("vektorlestirme-karsilastirma.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"En büyük boyutta NumPy, döngüden {loop_times[-1]/vec_times[-1]:.0f}x daha hızlı")
```

Çalıştırdıktan sonra Colab'ın sol panelinden `vektorlestirme-karsilastirma.png` dosyasını indir ve şu klasöre koy:
`/Users/kaan/ai-muhendisligi/notlar/ay-1-temeller/hafta-1-python-veri/gorseller/`

Bana haber ver, sonucu birlikte yorumlayalım (kaç kat hızlanma çıktı, neden log-scale kullandık, vb.).

### Alıştırma 2 — Pandas ile mini EDA

Colab'da hazır gelen bir veri setiyle (Seaborn'un `titanic` veri seti pratik, tek satırla gelir):

```python
import seaborn as sns
df = sns.load_dataset("titanic")

df.info()
df.describe()

# Soru 1: Sınıfa (pclass) göre hayatta kalma oranı nedir?
df.groupby("pclass")["survived"].mean()

# Soru 2: Cinsiyete göre yaş ortalaması nedir?
df.groupby("sex")["age"].mean()

# Bonus: pclass + sex kırılımında hayatta kalma oranı (crosstab)
pd.crosstab(df["pclass"], df["sex"], values=df["survived"], aggfunc="mean")
```

Bu üç sorunun cevaplarını (sayıları) buraya not düş, bana kısaca yorumunu söyle — sonraki haftalarda bu veri setine ML modeli de kuracağız, tanış bakalım.

---

## 4. Kaynaklar
- [Kaggle – Python](https://www.kaggle.com/learn/python) — hızlı Python tazeleme
- [Kaggle – Pandas](https://www.kaggle.com/learn/pandas) — bu haftanın pandas kısmını derinleştirir
- [PyTorch Tutorials](https://pytorch.org/tutorials/) — tensör mantığı (NumPy'a çok benzer), ileride sürekli döneceğiz

## 5. Durum
- [x] `xcode-select --install` çalıştırıldı
- [x] ~~Google Colab'a giriş yapıldı~~ → Colab yerine yerel ortam kuruldu (Python 3.14 + numpy/pandas/matplotlib/seaborn, VS Code'da notebook). SSL sertifikaları `Install Certificates.command` ile düzeltildi.
- [x] Alıştırma 1 tamamlandı — grafik `kod/ay-1/hafta-1/` altında
- [x] Alıştırma 2 tamamlandı — sorular cevaplandı
- [ ] Notebook'a kendi yorumunu markdown hücresi olarak yaz (isteğe bağlı)

## 6. Hafta 1 sonuçları (16–19 Ekim 2026)

**Alıştırma 1 — Döngü vs NumPy**
- Grafik ilk çalıştırmada NumPy'ı sadece ~2x hızlı gösterdi. Sebep NumPy değil, **ölçüm yöntemi**: her boyut tek kez ölçülüyor ve ilk çalıştırmada 80 MB'lık bellek ayırma maliyeti süreye biniyor.
- Doğru ölçünce (ısındır + 5 kez ölç + en küçüğü al) 10 milyon elemanda: döngü ~0.24 sn, NumPy ~0.003 sn → **~75x**.
- En küçük boyutta (10 bin) NumPy daha yavaş çıktı: her çağrının sabit bir hazırlık maliyeti var. **Vektörleştirme büyük veride kazandırır.**
- Log eksende iki çizgi arasındaki dikey mesafe **oranı** gösterir (bir ızgara aralığı = 10x).

**Alıştırma 2 — Titanic EDA**
- Eksik veri: `age` 177 eksik (~%20), `deck` 688 eksik (~%77, büyük ihtimalle kullanılamaz), `embarked` 2 eksik.
- Kopya sütunlar: `class`=`pclass`, `alive`=`survived` (model kurarken çıkar — cevabın kendisi!), `embark_town`=`embarked`.
- Sınıfa göre hayatta kalma: 1. sınıf %63, 2. sınıf %47, 3. sınıf %24.
- Cinsiyete göre yaş ortalaması: kadın ~27.9, erkek ~30.7 → fark küçük.
- Sınıf × cinsiyet: 1. sınıf kadın %97 … 3. sınıf erkek %13.5. **Cinsiyetin etkisi sınıftan güçlü** ("önce kadınlar ve çocuklar"). Sınıfın etkisi cinsiyete göre farklı → **etkileşim**.

## Sıradaki adım
Hafta 2: Lineer Cebir & Olasılık/İstatistik → `../hafta-2-lineer-cebir-istatistik/`

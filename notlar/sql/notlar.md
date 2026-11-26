# SQL Haftası (ek konu — rotada yok)

**Neden SQL?** Gerçek hayatta veri CSV dosyalarında değil, **veritabanlarında** durur: bir bankanın müşterileri, bir e-ticaret sitesinin siparişleri, bir uygulamanın kullanıcıları. Bu veriye ulaşmanın ortak dili **SQL**'dir (*Structured Query Language*). Veri bilimi ve AI mühendisliği ilanlarının çoğunda isteniyor; RAG sistemlerinde (Ay 4) de veritabanı kullanacağız.

**Karar:** 2026-11-02 — Hafta 3 bitti, Hafta 4'ten önce 5 oturumluk yoğun SQL. Sonra: GitHub → Hafta 4 (Kaggle projesinde SQL kullanarak).

**Kod:** `kod/sql/` — her oturumun notebook'u + `veri/titanic.csv` (Kaggle'ın orijinal Titanic verisi, isimlerle birlikte).

---

## Plan

| Oturum | Konu | Durum |
|---|---|---|
| 1 | Temeller: `SELECT`, `FROM`, `WHERE`, `AND/OR`, `ORDER BY`, `LIMIT`, `DISTINCT`, `COUNT` | ✅ Bitti (+ ekstra E1–E10) |
| 2 | Gruplama: `GROUP BY`, `AVG/SUM/MIN/MAX`, `HAVING`, `LIKE`, `NULL` | ✅ Bitti (2026-11-10) |
| 3 | `JOIN` — tabloları birleştirmek (çok tablolu veritabanı) | ✅ Bitti (2026-11-23) |
| 4 | İleri: alt sorgular, `CASE`, pencere fonksiyonları | ⏸ Ayrı oturum yok — haftada ~1 saat ek çalışma |
| 5 | SQL + Python: SQL ile veri çekip Pandas/ML'e aktarmak | ✅ Bitti (2026-11-23) |

**Plan değişikliği (2026-11-23):** Program geride olduğu için SQL kısaltıldı: Oturum 5 → GitHub → Hafta 4. Oturum 4 konuları haftalık ek çalışmaya dağıtıldı.

**Ek alıştırma:** [SQLBolt](https://sqlbolt.com) — tarayıcıda interaktif dersler (oturumlar arasında pekiştirmek için).

---

## Büyük resim

**Veritabanı** = birbirine bağlı **tablolardan** oluşan, düzenli bir veri deposu. Excel dosyası gibi düşün ama milyonlarca satırı kaldırabilen, birçok kişinin aynı anda kullanabildiği bir Excel.

**SQL** = veritabanına **soru sorma** dili. Neredeyse İngilizce cümle gibi okunur:

```sql
SELECT name, age          -- şu sütunları getir
FROM passengers           -- şu tablodan
WHERE pclass = 1          -- şu şartı sağlayan satırları
ORDER BY age DESC         -- yaşa göre büyükten küçüğe sırala
LIMIT 5;                  -- sadece ilk 5'ini göster
```

## Pandas ↔ SQL (zaten bildiklerinin karşılığı)

| Ne yapmak istiyorsun | Pandas (bildiğin) | SQL |
|---|---|---|
| Sütun seç | `df[["name", "age"]]` | `SELECT name, age FROM passengers` |
| İlk 5 satır | `df.head()` | `... LIMIT 5` |
| Filtrele | `df[df["age"] > 60]` | `... WHERE age > 60` |
| Sırala | `df.sort_values("fare", ascending=False)` | `... ORDER BY fare DESC` |
| Farklı değerler | `df["embarked"].unique()` | `SELECT DISTINCT embarked ...` |
| Say | `len(df)` | `SELECT COUNT(*) ...` |
| Grupla | `df.groupby("pclass")["survived"].mean()` | `... GROUP BY pclass` (Oturum 2) |

---

## Oturum 1 — Temeller

| Komut | Ne yapar | Örnek |
|---|---|---|
| `SELECT` | Hangi sütunlar? (`*` = hepsi) | `SELECT name, age` |
| `FROM` | Hangi tablodan? | `FROM passengers` |
| `WHERE` | Hangi satırlar? (şart) | `WHERE sex = 'female'` |
| `AND` / `OR` | Şartları birleştir (ve / veya) | `WHERE pclass = 1 AND age < 18` |
| `ORDER BY` | Sırala (`ASC` küçükten büyüğe, `DESC` büyükten küçüğe) | `ORDER BY fare DESC` |
| `LIMIT` | Kaç satır göster? | `LIMIT 10` |
| `DISTINCT` | Tekrarları at, farklı değerleri göster | `SELECT DISTINCT embarked` |
| `COUNT(*)` | Satırları say | `SELECT COUNT(*) FROM passengers` |
| `AS` | Sonuç sütununa isim ver | `COUNT(*) AS yolcu_sayisi` |

**Dikkat edilecekler:**
- **Metin** tek tırnak içinde: `'female'`. **Sayı** tırnaksız: `1`.
- Boş değer kontrolü `= NULL` ile değil, **`IS NULL`** ile yapılır.
- SQL komutları büyük harfle yazılır (gelenek, zorunlu değil); okumayı kolaylaştırır.
- **Yazılış sırası sabittir:** `SELECT → FROM → WHERE → ORDER BY → LIMIT`.

---

## Oturum 2 — Gruplama (2026-11-09 / 2026-11-10)

**Neden?** Tek bir ortalama ("herkesin %38'i kurtuldu") bir şey anlatmıyor. Asıl soru **gruplar arasındaki fark**: "Kim kurtuldu? Hayatta kalmayı ne etkiledi?" Bu, Hafta 3'te ML modeline sorduğumuz sorunun aynısı; bu sefer cevabı SQL ile, veriye bakarak bulduk.

### Konu 1: Özet fonksiyonları (aggregate)

Birçok satırı alıp **tek bir sayıya** indirirler.

| Fonksiyon | Ne yapar | Örnek | Titanic sonucu |
|---|---|---|---|
| `COUNT(*)` | Satırları say | `SELECT COUNT(*) FROM passengers` | 891 |
| `AVG(x)` | Ortalama | `SELECT AVG(fare) FROM passengers` | 32.204... |
| `SUM(x)` | Toplam | `SELECT SUM(fare) FROM passengers` | 28693.95 |
| `MIN(x)` | En küçük | `SELECT MIN(age) FROM passengers` | 0.42 |
| `MAX(x)` | En büyük | `SELECT MAX(fare) FROM passengers` | 512.33 |
| `ROUND(x, n)` | `n` basamağa yuvarla | `SELECT ROUND(AVG(fare), 2)` | 32.2 |

- **AVG(survived) hilesi:** `survived` sadece 0 ve 1 → ortalaması = **hayatta kalma oranı** (0.38 = %38).
- Fonksiyonlar iç içe yazılabilir; içten dışa okunur: `ROUND(AVG(fare), 2)`.
- `AVG`, `SUM`, `MIN`, `MAX` **NULL değerleri atlar**.

### Konu 2: GROUP BY

Tabloyu gruplara ("odalara") böler, özet fonksiyonunu **her grup için ayrı** hesaplar.

```sql
SELECT pclass, COUNT(*) AS kisi, ROUND(AVG(survived), 2) AS survival_rate
FROM passengers
GROUP BY pclass
```

- **Kural:** `GROUP BY`'a ne yazdıysan `SELECT`'e de onu yaz. Yazmazsan SQL **hata vermez ama yanlış sonuç** verir.
- **Oranın yanına hep `COUNT(*)` koy.** 2 kişilik grubun %100'ü bir şey kanıtlamaz (limanı NULL olan 2 kişi).
- **İki sütunla gruplama:** `GROUP BY pclass, sex` → 3 sınıf × 2 cinsiyet = 6 grup.
- **ORDER BY'da AS ismi kullanılabilir:** `ORDER BY survival_rate DESC`.
- **WHERE + GROUP BY:** `WHERE sex = 'male'` önce kadınları atar, sonra kalanlar gruplanır.

### Konu 3: HAVING

| | Ne zaman çalışır? | Neyi eler? | Örnek |
|---|---|---|---|
| `WHERE` | Gruplamadan **önce** | Tek tek **yolcuları** | `WHERE sex = 'male'` |
| `HAVING` | Gruplamadan **sonra** | **Grupları** | `HAVING survival_rate > 0.5` |

- Şartta `COUNT`/`AVG` gibi bir hesap varsa → **HAVING**. Tek yolcuya bakıyorsa → **WHERE**.
- `> 0.5` ile `>= 0.5` farklı: 3. sınıf kadınlar tam 0.50 → `>` ile elenir, `>=` ile kalır.

### Konu 4: LIKE

Metnin **tamamını değil, bir parçasını** aramak için. `=` tam eşleşme ister, LIKE ister.

| Yazış | Anlamı | Örnek |
|---|---|---|
| `LIKE 'A%'` | A ile başlayan | `'Brown%'` → 4 kişi |
| `LIKE '%son'` | son ile biten | Andersson, Johnson |
| `LIKE '%Mrs.%'` | içinde Mrs. geçen | 125 |
| `LIKE '_a%'` | 2. harfi a olan (`_` = tam 1 harf) | |
| `NOT LIKE '%Mr.%'` | içinde Mr. geçmeyen | 374 |

- `%` = "burada ne olursa olsun, kaç harf olursa olsun".
- İsimler soyadıyla başlar (`Cumings, Mrs. John...`) → unvan ararken **iki tarafa da** `%` koy.
- `WHERE name = 'Brown%'` ❌ → `%` sadece LIKE ile çalışır.
- SQLite'ta LIKE büyük/küçük harfe bakmaz; `=` bakar.

### Yazılış sırası (güncel)

`SELECT → FROM → WHERE → GROUP BY → HAVING → ORDER BY → LIMIT`

### Bugünkü hatalar

| Yanlış | Doğru | Neden |
|---|---|---|
| `SELECT embarked ... GROUP BY sex` | `GROUP BY embarked` | Hata vermez, sonuç yanlış (kadın/erkek sayıları çıktı) |
| `WHERE sex = 'female'` + `GROUP BY pclass, sex` | WHERE'i sil | Erkekler gruplamadan önce elendi, 6 yerine 3 satır |
| `ORDER BY survived_rate` | `ORDER BY survival_rate` | `no such column` → yazılışı harf harf kontrol et |
| Açıklama satırını sorguya kopyalamak | `-- not` | `syntax error near "Değişen"` |
| `ORDER BY DESC` | `ORDER BY survival_rate DESC` | Hangi sütun? |
| `LIKE "Mrs.%"` | `LIKE '%Mrs.%'` | Tek tırnak + isim soyadıyla başlıyor |
| `LIKE ''%Mrs.%'` | `LIKE '%Mrs.%'` | Çift tek tırnak = boş metin → `syntax error near "%"` |
| `AS kişi` | `AS kisi` | Türkçe harf yok |

💡 DB Browser metinleri **kırmızı** gösterir. Kırmızı değilse tırnağa bak.

### Veriden öğrendiklerimiz

| pclass | sex | kisi | survival_rate |
|---|---|---|---|
| 1 | female | 94 | 0.97 |
| 2 | female | 76 | 0.92 |
| 3 | female | 144 | 0.50 |
| 1 | male | 122 | 0.37 |
| 2 | male | 108 | 0.16 |
| 3 | male | 347 | 0.14 |

- Sınıfa göre: 1. sınıf %63, 2. sınıf %47, 3. sınıf %24.
- Cinsiyete göre: kadın %74 (314 kişi), erkek %19 (577 kişi).
- Limana göre: C %55 (168), Q %39 (77), S %34 (644), NULL 2 kişi.
- **Cinsiyet sınıftan önemli:** en fakir kadınlar (0.50) en zengin erkeklerden (0.37) daha çok kurtulmuş. En şanslı ile en şanssız grup arasında 7 kat fark.
- Unvana göre: Mrs. 0.79 (125), Miss. 0.70 (182), Master. (erkek çocuk) 0.57 (40), Mr. 0.16 (517) → "önce kadınlar ve çocuklar" gerçekten uygulanmış.
- Hafta 3'teki karar ağacı da aynı sırayı öğrenmişti: önce cinsiyet, sonra sınıf.

---

## Oturum 3 — JOIN (2026-11-16 → 2026-11-23)

**Veri:** `kod/sql/veri/chinook.db` — hayali bir dijital müzik mağazası (iTunes gibi), **11 tablo**. Titanic tek tabloydu; gerçek veritabanları ise bilgiyi tablolara böler ki aynı şey tekrar tekrar yazılmasın ("Iron Maiden" 213 şarkıda değil, Artist tablosunda **bir kere** yazılı).

**Neden JOIN?** Soru birden fazla tabloya dokunuyorsa (ör. "en çok şarkısı olan sanatçı"), bölünmüş tabloları tekrar birleştirmek gerekir.

### Köprü sütunu (anahtar)

| Terim | Anlamı | DB Browser'da |
|---|---|---|
| **Primary Key (PK)** | Tablodaki her satırın kendi numarası (`Artist.ArtistId`) | sarı anahtar |
| **Foreign Key (FK)** | Başka tablonun numarasını tutan sütun (`Album.ArtistId`) | tablo + anahtar simgesi |

- Köprü **her zaman Id sütunudur.** Aynı isimde olmak yetmez: `Track.Name` (şarkı adı) ile `Artist.Name` (sanatçı adı) hiçbir zaman eşit olmaz.
- Elle takip: *Fast As a Shark* → `AlbumId = 3` → *Restless and Wild* → `ArtistId = 2` → **Accept**. JOIN bunu 3503 şarkı için tek seferde yapar.

### 3 tablolu JOIN — zincir

```
Track --(AlbumId)--> Album --(ArtistId)--> Artist
```

```sql
SELECT Artist.Name AS artist, COUNT(*) AS song_count
FROM Track
JOIN Album  ON Track.AlbumId  = Album.AlbumId
JOIN Artist ON Album.ArtistId = Artist.ArtistId
GROUP BY Artist.Name
ORDER BY song_count DESC
LIMIT 5;
```
→ Iron Maiden 213, U2 135, Led Zeppelin 114, Metallica 112, Lost 92.

- Her yeni tablo = **bir JOIN satırı daha.**
- `JOIN`'den sonra **tablo** gelir, sütunlar `ON`'dan sonra.
- Eşitliğin sol tarafı: numara **hangi tablodaysa** o (`Album.ArtistId`; Track'te ArtistId yok).
- Aynı isimde sütun birden fazla tabloda varsa **`Tablo.Sütun`** zorunlu → yoksa `ambiguous column name: Name`.
- JOIN her eşleşme için bir satır üretir (3 albümlü sanatçı 3 satır). COUNT bu satırları sayar.

### LEFT JOIN

| | `JOIN` | `LEFT JOIN` |
|---|---|---|
| Ne getirir | Sadece **iki tarafta da eşleşen** satırlar | **Soldaki tablonun hepsi** + sağdan eşleşenler |
| Eşleşmeyen | Sessizce **atılır** | Sağ taraf sütunları **NULL** |
| Artist 24–27 | 4 satır (25, 26 kayıp) | 6 satır (25, 26 → Title NULL) |

- "Sol" tablo = `FROM`'a yazılan tablo.
- **Kalıp — "A'da olup B'de karşılığı olmayanlar":**

```sql
SELECT Artist.ArtistId, Artist.Name
FROM Artist
LEFT JOIN Album ON Artist.ArtistId = Album.ArtistId
WHERE Album.Title IS NULL;
```
→ **71** sanatçının albümü yok (275 − 204 = 71 ✔️). Hiç sipariş vermemiş müşteri, hiç satılmamış ürün… hepsi bu kalıp.

- `BETWEEN 24 AND 27` = `>= 24 AND <= 27` (uçlar dahil).

### Yazılış sırası (güncel)

`SELECT → FROM → JOIN … ON → WHERE → GROUP BY → HAVING → ORDER BY → LIMIT`

### Bu oturumun hataları

| Yanlış | Doğru | Neden |
|---|---|---|
| `JOIN ArtistId` | `JOIN Artist ON ...` | JOIN'den sonra tablo gelir |
| `ON Track.Name = Album.Name` | `ON Track.AlbumId = Album.AlbumId` | Köprü Id'dir, isim değil |
| `SELECT name playlist` | `SELECT Track.Name, ...` | Virgül yok → gizli takma ad; yanlış tablo |
| `GROUP BY Name` | `GROUP BY Artist.Name` | Hangi Name? (ambiguous) |
| `Artist.artist.Id` | `Artist.ArtistId` | Nokta sadece tablo ile sütun arasında |
| `joın`, `albüm`, `artıst`, `artistıd` | `JOIN`, `Album`, `Artist`, `ArtistId` | Türkçe harf → klavyeyi **ABC**'ye al |

---

## Oturum 5 — SQL + Python → ML (2026-11-23)

**Notebook:** `kod/sql/sql-5-python.ipynb`

**Neden?** Gerçek projede akış: `Veritabanı --(SQL)--> DataFrame --> model`. DB Browser'daki sonuç sadece ekranda kalır; Python'da DataFrame olur → pandas + sklearn + grafik çalışır.

```python
import sqlite3
import pandas as pd
baglanti = sqlite3.connect("titanic.db")          # dosyayı aç (Open Database)
df = pd.read_sql("SELECT * FROM passengers", baglanti)   # sorgu → DataFrame
```
- `connect("dosya.db")` = **dosya**; `FROM passengers` = içindeki **tablo**.
- Birden fazla bağlantı olabilir: `chinook = sqlite3.connect("veri/chinook.db")`.

### CASE WHEN — SQL'de "eğer … ise"
```sql
CASE WHEN sex = 'female' THEN 1 ELSE 0 END AS sex
```
- Yeni sütun üretir, tabloyu değiştirmez. Model sadece sayı anlar → metni sayıya çevirir.
- `'male'` yazmak hata vermez ama sütun adıyla içerik ters düşer.

### Feature engineering — `is_mr`
```sql
CASE WHEN name LIKE '%Mr.%' THEN 1 ELSE 0 END AS is_mr
```
- Oturum 2 bulgusu (Mr. kurtulma 0.16) → modele yeni ipucu. 517 yolcu.
- **Nokta önemli:** `'%Mr%'` Mrs.'i de yakalar.

| Karar ağacı | derinlik 3 | derinlik 4 |
|---|---|---|
| is_mr yok (Hafta 3 ile aynı) | %81.0 | %77.1 |
| is_mr var | **%82.1** | **%84.9** |

- Model aynı, sadece daha iyi bilgi → daha iyi sonuç. İyi özellik eklenince en iyi derinlik de değişti (4. soru artık ezber değil, işe yarıyor).
- Dikkat: test 179 kişi, +%3.9 ≈ 7 yolcu; tek bölme → Hafta 4'te cross-validation.

### JOIN → DataFrame → grafik (Chinook)
```python
turler = pd.read_sql("""
SELECT Genre.Name AS genre, COUNT(*) AS song_count
FROM Track
JOIN Genre ON Track.GenreId = Genre.GenreId
GROUP BY Genre.Name ORDER BY song_count DESC LIMIT 10
""", chinook)
turler.sort_values("song_count").plot.barh(x="genre", y="song_count", legend=False);
```
- Rock 1297 (3503 şarkının 1/3'ünden fazlası), Latin ~580, Metal ~375.
- `barh` ilk satırı en alta çizer → küçükten büyüğe sırala. Sondaki `;` → `<Axes…>` yazısını gizler.

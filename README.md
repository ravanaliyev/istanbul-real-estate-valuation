# Gayrimenkul Değerleme ve Kira Tahmin Motoru

## Kurulum (macOS)

1. **Postgres.app**'i kur (postgresapp.com), aç ve **Initialize**'a bas.
2. Proje klasörünü hazırla. İçinde şu dosyalar olsun:
   ```
   emlak/
   ├── HouseData.csv
   ├── schema.sql
   ├── load_data.py
   └── requirements.txt
   ```
3. Terminalde:
   ```bash
   cd emlak
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   python load_data.py
   ```

`load_data.py`, `emlak` veritabanı yoksa onu oluşturur, tabloları sıfırdan kurar ve veriyi yükler.
Her çalıştırmada tablolar silinip yeniden oluşturulur.

Postgres.app dışında bir kurulum kullanıyorsan (kullanıcı adı ya da şifre farklıysa):
```bash
export DATABASE_URL="postgresql+psycopg2://kullanici:sifre@localhost:5432/emlak"
```

## Tablolar

| Tablo         | İçerik |
|---------------|--------|
| `ham_ilanlar` | CSV'nin hiç değiştirilmemiş hali (25.155 satır) |
| `ilceler`     | 39 ilçe |
| `mahalleler`  | 730 mahalle (ilçeye bağlı) |
| `ilanlar`     | Temizlenmiş daire ve rezidans ilanları (22.832 satır, 5.247'sinde kira bilgisi var) |
| `modeller`    | Eğitilen her model: adı, hedefi (fiyat/kira), hiperparametreleri |
| `metrikler`   | Her modelin RMSE / MAE / MAPE / R² değerleri ve zaman damgası |
| `tahminler`   | Test seti ve arayüzden gelen tahminler, zaman damgasıyla |
| `v_ilanlar`   | Görünüm: ilanlar + mahalle + ilçe adı (model eğitiminde kullanılacak) |

## Temizleme kuralları

- Birebir tekrar eden 171 ilan atıldı.
- Sadece **Daire** ve **Residence** tutuldu (villa, bina, yalı vb. atıldı).
- Fiyat 100 bin ile 100 milyon TL, brüt alan 30 ile 1000 m² arasında olmalı.
- m² fiyatında en uçtaki %0,5'lik dilimler (alt ve üst) aykırı değer sayılıp atıldı.
- Kira 500 ile 100.000 TL arasında değilse NULL yapıldı; ilan fiyat modelinde kalmaya devam eder.
- Net m² brüt m²'den büyükse NULL yapıldı.
- Bina yaşı aralıkları orta noktaya çevrildi (5-10 → 7, 21 ve üzeri → 25).
- Kat bilgisi sayıya çevrildi: bodrum/kot < 0, giriş ve bahçe katı = 0, çatı katı = bina kat sayısı.

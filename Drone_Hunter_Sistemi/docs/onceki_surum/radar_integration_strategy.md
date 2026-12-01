# Radar Projesine Dokunmadan Entegrasyon Stratejisi

## Temel Karar

Radar projesi ayri ve dokunulmaz kalir.

- Radar projesinin klasor yapisi degismez.
- Radar projesinin kodlari degismez.
- Radar projesinin launch akisi degismez.
- Radar projesi kendi yarismasi icin ayri sunulabilir.

DroneHunter entegrasyonu radar projesinin disinda yapilir.

## Mimari

1. Radar sistemi kendi terminalinde calisir.
2. Ayrica ayri bir izleyici/kayitci surec calisir.
3. Bu surec radar terminalinden veya radarin ayri cikti kanalindan gelen veriyi disaridan toplar.
4. Toplanan veri DroneHunter tarafindaki integration klasorunde normalize edilir.
5. Fusion katmani radar + kamera + akustik veriyi birlestirir.
6. Son karar STM32'ye gonderilir.

## Neden Bu Yontem Secildi

- Radar projesi bozulmaz.
- Diger yarismada radar projesi tek basina sunulabilir.
- DroneHunter sistemi radar olmadan da gelistirilebilir.
- Entegrasyon katmani bagimsiz test edilebilir.

## Sunumda Nasil Anlatilir

"Hiperbolik radar sistemi bagimsiz bir alt moduldur. Mevcut calisma butunlugu korunmustur. Savunma prototipi ile entegrasyon, radar cekirdegine dokunmadan gelistirilen ayri bir gozlem ve veri kopru katmani uzerinden saglanmistir."

## Sunum Gunu Akisi

### Radar projesi tek basina sunulacaksa

1. Radar projesini kendi klasorunden acin.
2. Kendi standart calisma komutuyla baslatin.
3. Hiperbolik radar mantigini ve sonuc ekranini gosterin.
4. Entegrasyon katmanindan bahsetmeyin veya sadece "ayri bir entegrasyon katmani hazir" deyin.

### DroneHunter sistemi sunulacaksa

1. Radar projesini kendi dogal akisiyla calistirin.
2. DroneHunter tarafinda izleyici/kayitci katmanini ayri baslatin.
3. Kamera ve akustik modullerini calistirin.
4. Fusion sonucunu ekranda gosterin.
5. STM32 fiziksel tepki uretsin.

## Guvenlik Notu

Radar projesini hicbir zaman entegrasyon denemeleri icin dogrudan duzenlemeyin.
Tum deneyler DroneHunter tarafindaki integration klasorunde yapilmalidir.

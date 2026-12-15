# Valeya Set Reader B03

**[Built with Bilge](https://bilge.gov.tr/license) · Bilge ile geliştirilmiştir**

Bir durum listesi, bir soru ve 2–8 seçenek verildiğinde olası cevap kümelerini puanlayan bağımsız bir metin sınıflandırıcısı. Türkçe örneklerde hangi girişlerin açık olduğunu, hangilerinin kapalı kaldığını ve hangi kayıtlarda bilginin eksik olduğunu inceleyebilirsiniz. Yalnızca metin alır. Serbest metin veya yeni seçenek üretmez.

**Araştırma ön sürümü.** Bu paketin en öğretici sonucu modelin nerede başarısız olduğudur. 800 simülasyonda ağ tek başına 327, yerel sözcük ipuçları tek başına 750, ikisi birlikte 705 doğru verdi. Daha genel 280 soruda birleşik sürüm 83, eski R346 ise 82 doğru verdi. Bir soruluk fark üstünlük kanıtı değildir. B03, doğru cevabın bir veya daha çok somut seçenek olduğu 120 sorunun hiçbirinde tam kümeyi bulamadı. Gerçek iş akışlarında otomatik karar için kullanmayın.

[Ölçümler](BENCHMARKS.md) · [Eğitim ve yeniden üretim](TRAINING.md) · [Kaynaklar](ATTRIBUTION.md) · [Lisans](LICENSE)

## Beş örneği çalıştırın

1. [Araştırma paketini indirin](https://github.com/Eta06/valeya-desicion/releases/tag/valeya-set-reader-b03). **valeya-set-reader-b03.zip** dosyasını açın. GitHub’ın otomatik kaynak arşivini aldıysanız ayrıca **reader.safetensors** dosyasını indirip `decide.py` ile aynı dizine koyun.
2. [Resmî temel modele](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) erişiminiz olmalı. Pakette yalnızca 84.963.428 baytlık güncellenen tensörler ve karar katmanı bulunur. İlk çalıştırma, izin verilen hesaptan yaklaşık 2,54 GB özgün ağırlığı ve ilgili dosyaları indirir. Kod sürümü ve SHA-256 özetlerini denetler.
3. Python 3.12 ile paketin içinden aşağıdaki komutları çalıştırın. İlk erişim için kendi Hugging Face hesabınızla oturum açın. Ortam zaten yetkiliyse giriş adımını atlayabilirsiniz.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
python decide.py --example --details
```

Windows PowerShell’de ilk iki satır için `py -3.12 -m venv .venv` ve `.\.venv\Scripts\Activate.ps1` kullanın. Sunucu gerekmez. İlk indirmeden sonra `--offline` ile çalıştırabilirsiniz. Dosyalarınız ayrı bir klasördeyse `--base-dir /temel/model/klasoru` verin. İstekler cihazda işlenir.

## Kendi sorunuz

Aşağıdaki nesneyi UTF-8 olarak `soru.json` dosyasına kaydedin.

```json
{
  "text": "Şimdi\nKuzey: Açık | Güney: Kapalı | Batı: Açık",
  "question": "Şimdi hangi girişler açık?",
  "options": [
    {"id": "N", "label": "Kuzey"},
    {"id": "S", "label": "Güney"},
    {"id": "W", "label": "Batı"}
  ],
  "selection_mode": "multiple",
  "max_selections": 2,
  "ask_clarification": true,
  "none_of_the_above": true
}
```

```bash
python decide.py --input soru.json --offline --details
python reader.py --input soru.json --offline
```

İlk komut ağ ve yerel ipuçlarını birlikte kullanır. İkincisi aynı ağı tek başına çalıştırır. Örneğin doğru kümesi N ve W. Seçeneklerde `description` alanı kullanılabilir. Yalnızca adlar verilirse seçenek kimlikleri giriş sırasının sıfırdan başlayan numaralarıdır. Bir JSON dizisiyle birden fazla bağımsız istek de verebilirsiniz. Her kayıt tek soru içerir.

```python
from decide import LocalReader

model = LocalReader(offline=True)
answer = model.predict({
    "text": "Şimdi\nAtlas: Kapalı\nLale: Bilinmiyor\nKoru: Kapalı",
    "question": "Şimdi hangi şubeler açık?",
    "options": ["Koru", "Lale", "Atlas"]
}, details=True)
print(answer["status"], answer["selected_labels"])
```

### Çıktıyı okuma

| Alan | Anlamı |
| --- | --- |
| `selected_ids`, `selected_labels` | Modelin seçtiği küme. Kimlikleri küme olarak kıyaslayın. |
| `status` | `selected`, `needs_clarification`, `none_of_the_above` veya `constraint_conflict`. |
| `probability` | İzin verilen eylemler içinde en yüksek skorlu cevabın normalize edilmiş puanı. Doğruluk garantisi vermez. |
| `options[].support` | Seçeneği içeren kümelerin toplam olasılığı. Çoklu seçimde bu değerlerin toplamı biri aşabilir. |
| `evidence_used` | En az bir seçenek için yerel bir işaret bulundu. |
| `neural_only`, `local_cues` | `--details` ile ağın ilk sonucu ve bağımsız metin işaretleri. |

`single` yalnızca tek elemanlı kümelere izin verir. `multiple` modunda en iyi küme `max_selections` sınırını aşarsa model onu kesmeden `supported_ids_before_cap` alanına yazar ve çatışma bildirir. Hiçbiri ve eksik bilgi seçenekleri ayrı kapatılabilir. İkisini de kapatmak hatalı seçim riskini artırır. Toplam girdi uzunluğu 768 model belirteciyle sınırlıdır.

Bu yan çalışma TÜBİTAK BİLGEM’in [Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) modelini temel alır. Herhangi bir kurumsal onay veya ortaklık iddiası yoktur. Valeya ana sürümü bundan bağımsızdır.

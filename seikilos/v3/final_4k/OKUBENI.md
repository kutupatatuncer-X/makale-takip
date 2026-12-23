# Seikilos steli, sürüm 3: 4K son render

Onaylanan sürüm 3 sahnesini 3840 x 2160, 24 kare/sn, 336 kare (14 sn) olarak
üretir. Sahne dosyası değiştirilmez; betik yalnızca çıktı ayarlarını belirler.

## Gerekenler

- Blender 5.3 veya daha yenisi (blender.org, ücretsiz)
- Desteklenen bir ekran kartı ve güncel sürücüsü: NVIDIA, AMD, Intel Arc ya da Apple Silicon
  (işlemcide 4K kare en çok 6,7 GB bellek kullandı; 8 GB ve üzeri kart belleği önerilir)
- Yaklaşık 20 GB boş disk alanı
- Şu klasör düzeni:

      v3/seikilos_v3.blend
      v3/final_4k/render_4k.py, 1_test.bat, 2_render.bat, 3_video.bat

## Windows

1. `1_test.bat`: üç kareyi tam kalitede üretir ve toplam süreyi tahmin eder.
   Kareler `output/test_3840` klasöründedir. Devam etmeden önce bunlara bakın.
2. `2_render.bat`: 336 karenin tümünü üretir. Kesilirse yeniden çalıştırın;
   bitmiş kareleri atlar, yarım kalanı baştan üretir.
3. `3_video.bat`: kareleri `output/seikilos_v3_4k.mp4` dosyasına dönüştürür.

## macOS ve Linux

`final_4k` klasöründe:

    blender -b ../seikilos_v3.blend -P render_4k.py -- test
    blender -b ../seikilos_v3.blend -P render_4k.py -- render
    blender -b -P render_4k.py -- video

macOS'ta `blender` yerine `/Applications/Blender.app/Contents/MacOS/Blender` yazın.

Hareket bulanıklığı, onaylanan önizlemedeki gibi kapalıdır; `--motion-blur` ile
açılabilir. Denenen üç karede fark çok azdı.

## Sorun çıkarsa

- "no supported graphics card found": ekran kartı sürücüsünü güncelleyin.
- "Out of memory": açık programları kapatın. Yetmezse komutun sonuna
  `--width 2560` ekleyin (video adımında da).
- Daha kısa süre için `--samples 128` ekleyin (varsayılan 256). Önce `test` ile
  ve farklı bir `--out` klasörüyle deneyin.

Görsel kaynakları ve lisansları: `../../references/README.md`. Videoyu
yayımlarken oradaki kaynak bilgilerini belirtin.
Mermer dokusu CC BY-SA 4.0 lisanslı bir fotoğraftan uyarlandığı için videoyu da
aynı lisansla paylaşmak en güvenli yoldur.

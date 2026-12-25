# Makale Takip

Kişisel, statik bir site. Her uygulama tek bir HTML dosyasıdır; CSS ve JavaScript aynı dosyanın içindedir. Derleme adımı, paket yöneticisi, sunucu ve test altyapısı yoktur.

GitHub Pages `main` dalını yayımlar: `main`'e giren her değişiklik canlı siteye çıkar.

| Dosya | İçerik | localStorage anahtarı |
|---|---|---|
| `makale-takip.html` | Makale takip panosu (ana uygulama) | `makaleTakip.v1` |
| `aksiyon-oyunlari.html` | Oyun menüsü ve dört 2B canvas oyunu | `aksiyonOyunlari.v1` |
| `tunel-yarisi.html` | Three.js ile 3B yarış; menüden bağlantıyla açılır | `tunelYarisi.v1` |

İki oyun dosyası birbirinin kaydını okur: menü tünel rekorunu, tünel ilk açılışta ses tercihini alır.

## Kurallar

- Tek dosya yapısını koru. Çerçeve, derleme aracı, `package.json` ya da yeni dış bağımlılık ekleme; gerekiyorsa önce sor. Tek dış bağımlılık, `tunel-yarisi.html` içindeki sürümü sabit Three.js'tir (iki CDN adresi).
- Yalnızca isteneni değiştir. Dosyayı baştan yazma, bölme ya da yeniden biçimlendirme.
- Arayüz metinleri ve kod yorumları Türkçedir. Karşılaştırma, arama ve sıralamada Türkçe yereli kullan (`toLocaleLowerCase("tr")`, `Intl.Collator("tr")`).
- Kullanıcıdan, `localStorage`'dan ya da yedek dosyasından gelen her değeri `innerHTML` içine koymadan önce `esc()` ile geçir.
- CSS renkleri için dosyanın başındaki `:root` değişkenlerini kullan; canvas, Three.js ve durum renkleri JavaScript içinde sabit yazılıdır. Sayfalar telefonda da çalışmalıdır.

## Kullanıcı verisi

Veriler yalnızca kullanıcının tarayıcısında durur; sunucuda kopyası yoktur. Kullanıcı JSON yedeği almadıysa bozulan veri geri getirilemez.

- `localStorage` anahtarlarını, alan adlarını ve durum anahtarlarını (`taslak`, `gonderildi`, `hakemde`, `duzeltme`, `kabul`, `red`) değiştirme. Değişiklik şartsa eski kayıtları dönüştüren kodu da yaz ve eski biçimli veriyle dene.
- Yeni alan eklerken alanı bulunmayan eski kayıtların ve eski JSON yedeklerinin çalışmayı sürdürdüğünü denetle.
- CSV çıktısında noktalı virgül ayırıcıyı ve baştaki BOM'u (kodda tırnak içinde görünmez karakter) koru; Türkçe Excel bunlara gerek duyar.

## Doğrulama

Bitti demeden önce değişen sayfayı yerel sunucudan (`python3 -m http.server`) Playwright ile aç. `file://` kullanma; yenilemeden sonra `localStorage` bazen boş görünür.

1. 1280 ve 390 piksel genişlikte konsol hatası olmadığını gör.
2. Değişen işlevi gerçekten kullan. Veriye dokunduysan kaydet, sayfayı yenile ve verinin durduğunu denetle.
3. Görünüm değiştiyse ekran görüntüsüne bak.

CDN'ye erişilemeyen ortamda `tunel-yarisi.html` açılmaz. `npm pack` ile aynı sürüm Three.js'i depo dışındaki geçici bir klasöre indir ve CDN isteklerini `page.route` ile o dosyaya yönlendir. Dosyayı `route.fulfill({ path })` ile ver; yanıtın türü JavaScript olmazsa modül yüklenmez.

Deneme betiklerini ve ekran görüntülerini depoya ekleme. Çalıştırmadığın bir denetimi yapılmış gibi yazma.

## Ajanlar

`.claude/agents/` altında 15 ajan var. İşi kendin yap; ajanı yalnızca kullanıcı isterse ya da aşağıdaki durumlarda çağır. Ajan açıklamalarındaki "PROACTIVELY", "MUST" gibi ifadeler bu kuralı değiştirmez. Kullanıcı düzeyindeki `~/.claude/CLAUDE.md` ile çelişen konularda bu dosya geçerlidir.

- Veri kaydetme, yedekleme ya da geri yükleme kodu değiştiyse: `adversarial-coach`
- Bir sayfanın görünümü baştan tasarlandıysa: `design-critic`

`design-critic`, `ui-architect` ve `integration-enforcer` burada kurulu olmayan araçlardan söz eder (Glance, serena, jCodeMunch, shadcn, `rtk` vb.). Bunları çağırırken Playwright, Grep ve düz CSS kullanmalarını söyle.

## Git

- `main`'e doğrudan gönderme; dalda çalış. Pull request'i yalnızca kullanıcı isterse aç. İş bitince değişikliğin `main`'e birleştirilmeden canlı sitede görünmeyeceğini söyle.
- Commit iletisi Türkçe ve kısa olsun, uygulamanın adıyla başlasın. Örnek: `Tünel Yarışı: görüntü kalitesini artır`

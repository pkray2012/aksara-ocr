# Aksara OCR

**OCR open source untuk aksara Jawa (ꦲꦤꦕꦫꦏ) dan Sunda (ᮃᮊ᮪ᮞᮛ ᮞᮥᮔ᮪ᮓ).** Arahkan ke foto, tangkapan
layar atau hasil scan, dan dapatkan teks Unicode yang bisa disalin, dari satu kata sampai satu halaman.

[English](README.md) · [Model card](docs/MODEL_CARD.md) · [Training](docs/TRAINING.md) ·
[Evaluasi](docs/EVALUATION.md) · [Aturan penulisan](docs/ORTHOGRAPHY.md) · [Kontribusi](CONTRIBUTING.md)

| NusaAksara (dokumen asli) | karakter benar | baris persis benar |
|---|---:|---:|
| Jawa, 809 baris | **91,1%** | 24,6% |
| Sunda, 823 baris | **95,9%** | 57,8% |

## Mulai cepat

```bash
git clone https://github.com/ziii08/aksara-ocr.git && cd aksara-ocr
pip install -e .
python tools/fetch_models.py     # model V2.5 -> models/v2.5/

python -m aksara_ocr foto.jpg    # cetak teksnya; --script jawa|sunda, --json untuk kotak per baris
python lens/server.py            # Aksara Lens di http://127.0.0.1:8765 (--tailscale untuk dibuka dari HP)
```

**Aksara Lens** mirip Google Lens: foto digelapkan, teks yang terbaca disorot, dan huruf atau baris
bisa diblok lalu disalin. Berjalan di komputer sendiri; gambar tidak disimpan kecuali server
dijalankan dengan `--log`.

## Cara kerja singkat

Halaman dibersihkan (panel layar, tepi gelap, titik halftone, cahaya tidak rata), baris dicari, tiap
baris dibaca model CRNN+CTC per aksara (TFLite, ~5 MB), lalu **aturan penulisan aksara** dipakai:
kalau bacaan paling mungkin tidak bisa ditulis (pangkon setelah sandhangan swara, dua panyigeg, pamaéh
setelah vokal, ...), decoder memilih bacaan sah yang paling mungkin. Model dilatih dari baris
render (teks NusaX dan Wikisource, 40 font, simulasi foto HP, layar dan cetakan lama) plus 19.000
baris scan buku Jawa domain publik dengan transkripsi Wikisource.

## Kontribusi

Laporan bacaan salah (dengan gambar yang boleh dibagikan), data dan kode sangat diterima. Baca
[CONTRIBUTING.md](CONTRIBUTING.md): format commit Conventional Commits, commit ditandatangani
(`git commit -s`, DCO), satu PR satu topik, dan angka sebelum/sesudah untuk perubahan yang
memengaruhi hasil OCR.

## Lisensi

Kode dan bobot model yang dirilis: [Apache-2.0](LICENSE) (lihat
[model card](docs/MODEL_CARD.md#license-of-the-weights)). Data dan font mengikuti lisensinya masing-masing ([NOTICE](NOTICE)):
korpus teks CC BY-SA 4.0, scan domain publik, font OFL / Apache / CC BY-SA. Data uji NusaAksara
(non-komersial) hanya dipakai untuk evaluasi dan tidak disebarkan.

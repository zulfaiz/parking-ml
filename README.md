# Klasifikasi Status Slot Parkir (UAS Machine Learning)

Klasifikator biner kosong/terisi per slot parkir dengan MobileNetV3-Small (PyTorch, transfer learning), dengan demo pada video parkiran.

## Hasil
- CNRPark+EXT (uji): akurasi 0,9935, F1 0,9944
- Tiga lot drone, diuji pada lot yang tidak dilihat saat latih: akurasi gabungan 0,985, F1 kelas kosong 0,97 (850 slot)

## Menjalankan demo
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe src\demo_footage.py Parking2

Dataset dan video tidak disertakan karena ukuran dan lisensi. Unduh sendiri:
- CNRPark+EXT: [https://www.kaggle.com/datasets/ddsshubham/cnrpark-ext]
- PKLot: [https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset]
- Video drone: [https://www.pexels.com/search/videos/parking/]

## Sumber
- Almeida dkk. (2015), PKLot.
- Amato dkk. (2017), CNRPark+EXT.

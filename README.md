## 🌟 About The Project

**Intelligent Manufacturing Control** menjembatani kesenjangan visibilitas antara lantai produksi (*shopfloor*) dan para pengambil keputusan (*Top Management*). 

Melalui integrasi ** AI Vision (YOLOv11 + Intel OpenVINO)** dan **LLM (Large Language Model) Log Summarization**, sistem ini mentransformasikan data visual mentah dari kamera CCTV pabrik menjadi wawasan strategis yang terstruktur:

1. **👁️ Real-Time Shopfloor Visibility (AI Vision)**
   - Mendeteksi secara langsung (*live*) keberadaan atau ketidakhadiran operator di stasiun kerja/mesin.
   - Menyajikan live video stream dengan bounding box serta telemetri status mesin tanpa lag/latency.

2. **🧠 Automated Executive Intelligence (LLM Summarization)**
   - Mengolah jutaan baris log transisi event (`OPERATOR_PRESENT` vs `OPERATOR_ABSENT`) menjadi laporan ringkasan berkala yang mudah dipahami oleh jajaran direksi dan manajer.
   - Mengidentifikasi pola bottleneck, frekuensi mesin yang ditinggalkan (*idle time*), serta korelasi kehadiran operator dengan pencapaian *Work Order* (WO).

3. **📊 Keputusan Berbasis Data Nyata (Data-Driven Decisions)**
   - Membedakan secara akurat apakah terhentinya jalur produksi diakibatkan oleh kendala teknis mesin (*breakdown*) atau kelalaian manning (*operator absent*).
   - Meningkatkan akurasi kalkulasi **OEE (Overall Equipment Effectiveness)** dan disiplin operasional di pabrik.

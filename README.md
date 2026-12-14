<div align="center">

<!-- Animated Typing Header -->
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=28&duration=3000&pause=1000&color=FF6B00&center=true&vCenter=true&width=750&lines=SmartVoter+AI+%F0%9F%97%B3%EF%B8%8F;Campaign+Poster+Face+%26+Metadata+Analyzer;Multi-Script+OCR+%2B+InsightFace+%2B+Vision+Pipeline" alt="Typing SVG" />

<p align="center">
  <b>An AI-driven political campaign poster analyzer that detects leaders, deduplicates repeated collage faces, and extracts multilingual poster metadata in real time.</b>
</p>

<!-- Badges -->
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/InsightFace-ONNX-FF4B4B?style=for-the-badge" />
  <img src="https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white" />
  <img src="https://img.shields.io/badge/Gemini_%26_Groq-Vision_AI-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" />
</p>

<p align="center">
  <a href="#-live-demo">Live Demo</a> •
  <a href="#-key-capabilities">Key Capabilities</a> •
  <a href="#-how-the-pipeline-works">Pipeline</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-deployment">Deployment</a>
</p>

<!-- Animated Gradient Divider -->
<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

</div>

## 🚀 Live Demo

Try **SmartVoter** live: **[https://smartvoter-megd.onrender.com/](https://smartvoter-megd.onrender.com/)**

---

## ✨ Key Capabilities

<table>
  <tr>
    <td width="50%">
      <h3>🎯 Precision Face Detection & DB Audit</h3>
      Detects leaders across single-face, multi-leader, and busy group posters using <b>InsightFace</b> embeddings and matches them against <code>smartvoter.db</code> with accurate bounding boxes.
    </td>
    <td width="50%">
      <h3>🧠 Universal Collage Deduplication</h3>
      Automatically collapses repeated detections of the same person across main portraits and small collage circles into a single clean entry—without dropping distinct leaders.
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h3>🇮🇳 Multilingual Poster-Text Fallback</h3>
      Reads leader names directly from poster text in <b>Hindi (Devanagari), Marathi, English</b>, and regional scripts when a face is not present in the local database.
    </td>
    <td width="50%">
      <h3>⚡ Live Camera & Instant Poster Scan</h3>
      Supports both drag-and-drop poster uploads and un-mirrored front-camera live scanning with <code>no-store</code> cache headers for instant UI updates.
    </td>
  </tr>
</table>

---

## ⚙️ How the Pipeline Works

```mermaid
flowchart LR
    A[🖼️ Campaign Poster / Camera] --> B[🔍 InsightFace Detection]
    B --> C{🗄️ SQLite DB Match?}
    C -- Yes --> D[✅ Candidate & Affidavit Card]
    C -- No --> E[👁️ Vision / OCR Poster Text]
    E --> F[🌐 Metadata & Script Fallback]
    D & F --> G[🧹 Name & Box Deduplication]
    G --> H[📊 Clean Deduplicated UI Output]

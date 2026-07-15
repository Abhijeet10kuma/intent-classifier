# Deployment Guide - IntentClassifier Pro

The `404: NOT_FOUND` error on Vercel occurs because of how this project is structured and the platform limits of Vercel.

---

## 🔍 Why Vercel is showing a `404`

### 1. No Root `index.html` File
Vercel is primarily a static frontend hosting platform. By default, it looks for an `index.html` file in the root directory. In your project:
* The dashboard is located at `backend/static/index.html` (served by FastAPI at `/`).
* The cinematic landing page is located at `nexus/index.html` (served by FastAPI at `/nexus`).
Since there is no static `index.html` directly at the root folder, Vercel doesn't know what to show and displays a **404**.

### 2. Vercel Serverless Limits vs. Machine Learning Models
Your backend is a **FastAPI server** that imports heavy packages (`torch`, `transformers`, `peft`) and loads a **0.5 Billion parameter model** (`Qwen/Qwen2.5-0.5B-Instruct`).
* **Package Size Limit:** Vercel has a serverless package size limit of **250MB (uncompressed)**. PyTorch and Transformers alone exceed **1GB**, meaning it cannot compile or build on Vercel.
* **RAM & Timeouts:** Loading Qwen on CPU requires about **2GB of RAM** and takes 5–10 seconds. Vercel serverless functions have a **1GB RAM limit** and a **10–15 second timeout**, which will cause the server to crash or timeout instantly on first load.

---

## 🚀 Recommended Deployment Solutions

To run this project in production, you have two options depending on where you want to host it.

### Option 1: Deploy on Render or Railway (Recommended - Easiest)
Render and Railway run persistent **Docker containers** instead of serverless functions. Since your project already includes a `Dockerfile` and `docker-compose.yml`, this is the easiest option.

#### Deployment Steps (Render):
1. Create a free account on [Render.com](https://render.com).
2. Click **New +** and select **Web Service**.
3. Connect your GitHub repository (`Abhijeet10kuma/intent-classifier`).
4. Set the following settings:
   * **Runtime:** `Docker`
   * **Plan:** Choose a tier with at least **2GB RAM** (to run Qwen model weights).
   * **Environment Variables:** Set `DATABASE_URL` to point to a PostgreSQL instance (Render provides a free PostgreSQL database).
5. Click **Deploy**. Render will read your `Dockerfile`, build the image, and serve the application (both frontend and backend).

---

### Option 2: Run Backend on a VPS (AWS, DigitalOcean)
If you want to run the project on a virtual private server (VPS) using Docker:

1. SSH into your VPS.
2. Clone your repository:
   ```bash
   git clone https://github.com/Abhijeet10kuma/intent-classifier.git
   cd intent-classifier
   ```
3. Run the project using docker-compose:
   ```bash
   docker compose up -d --build
   ```
This will start both the PostgreSQL database container and your FastAPI backend container.

---

### Option 3: Deploy Frontend on Vercel, Backend on a Container
If you want to host the frontend (HTML/JS) on Vercel and the Python API on Render:
1. Modify the `fetch` calls in the frontend files (`nexus/index.html` and `backend/static/index.html`) to point to your hosted backend URL instead of relative paths:
   ```javascript
   // Change:
   fetch('/compare')
   // To:
   fetch('https://your-backend-url.onrender.com/compare')
   ```
2. Copy `nexus/index.html` or `backend/static/index.html` to the root folder as `index.html` so Vercel can find it.

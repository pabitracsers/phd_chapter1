# Deploying the Backend (Google Apps Script) + Frontend (GitHub Pages)

The survey page (`docs/index.html`) is hosted on **GitHub Pages**.
`gas_survey/Code.gs` is a small **API** that receives the answers and writes them into your **Google Sheet**.

## Step 1 — Create the Sheet and the API

1. https://sheets.google.com → new blank sheet → name it `PhD Handwriting Survey Data`.
2. **Extensions → Apps Script**.
3. Delete the default code in `Code.gs` and paste the contents of `gas_survey/Code.gs`.
   (There is **no** Index.html file in Apps Script any more.)
4. Set the admin password: Project Settings (gear) → *Script Properties* → *Add script property*
   → `ADMIN_PASSWORD` = your own password → Save.
5. **Deploy → New deployment → Web app**
   - Execute as: **Me**
   - Who has access: **Anyone**
   → Deploy → Authorize → copy the **Web app URL** (ends with `/exec`).
6. Test the API: open that URL in a browser. You should see
   `{"ok":true,"message":"Survey API is running. Use POST."}`

## Step 2 — Connect the page to the API

Open `docs/index.html`, find this line near the top of the `<script>` section and paste your URL:

```js
const API_URL = "PASTE_YOUR_APPS_SCRIPT_WEB_APP_URL_HERE";
```

The Web app URL is not a secret (participants' browsers need it), so it is fine to commit it.

## Step 3 — Publish the page on GitHub Pages

1. Push the project to GitHub (see README, Part A).
2. Repo → **Settings → Pages** → *Build and deployment* → Source: **Deploy from a branch**
   → Branch: **main**, folder **/docs** → Save.
3. After about a minute your survey is live at
   `https://<your-username>.github.io/<repo-name>/`  ← share this link with participants.
   (GitHub Pages on a free account needs a **public** repository.)

## Step 4 — Let Python read the Sheet

In the Sheet: **Share → General access → Anyone with the link → Viewer**.
Copy the Sheet ID from its URL (`.../spreadsheets/d/<SHEET_ID>/edit`) into `config.json`
(see README, step C1).

## Updating later

- Changed `docs/index.html` → `git push` (Pages updates in ~1 minute).
- Changed `Code.gs` → paste in Apps Script, then **Deploy → Manage deployments → ✏️ →
  Version: New version → Deploy**. The URL stays the same.

## Troubleshooting

| Problem | Fix |
|---|---|
| Page says "API_URL is not configured" | Paste your `/exec` URL into `docs/index.html` and push |
| Submit shows a network error | Deployment must be *Execute as: Me*, *Access: Anyone*; redeploy a **new version** after editing `Code.gs` |
| Opening the `/exec` URL asks you to sign in | Access is not set to *Anyone* |
| Admin view says "Incorrect password" | Add the `ADMIN_PASSWORD` Script Property |
| Data missing in Sheet | The script must be created from **inside** the Sheet (Extensions → Apps Script) |

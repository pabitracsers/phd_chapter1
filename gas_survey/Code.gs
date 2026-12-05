// =============================================================
// Code.gs  —  Server-side logic
// PhD Survey: Handwriting-Based Personality Identification
// =============================================================
//
// HOW TO DEPLOY (read README.md for full steps):
//   1. Go to script.google.com → New Project
//   2. Paste this file into Code.gs
//   3. Create Index.html and paste that file's content
//   4. Save → Deploy → New Deployment → Web App
//      • Execute as: Me
//      • Who has access: Anyone
//   5. Copy the Web App URL and share with participants
// =============================================================

// ── Configuration ─────────────────────────────────────────────
const SHEET_NAME      = "Responses";
const SHEET_SCORES    = "Scores";
// Admin password is NOT stored in code (safe for public GitHub repos).
// Set it in: Apps Script -> Project Settings -> Script Properties
//   Property: ADMIN_PASSWORD   Value: <your own password>
function getAdminPassword_() {
  return PropertiesService.getScriptProperties().getProperty("ADMIN_PASSWORD");
}

// ── Entry Points (API only — the survey page lives on GitHub Pages) ──────────
function doGet(e) {
  return json_({ok: true, message: "Survey API is running. Use POST."});
}

function doPost(e) {
  try {
    const body = JSON.parse(e.postData.contents);
    if (body.action === "submit") return json_(submitSurvey(body));
    if (body.action === "stats")  return json_(getAdminStats(body.password));
    return json_({success: false, error: "Unknown action"});
  } catch (err) {
    return json_({success: false, error: String(err.message || err)});
  }
}

function json_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj))
    .setMimeType(ContentService.MimeType.JSON);
}

// ── Sheet Setup ───────────────────────────────────────────────
function getOrCreateSheet(name) {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  let sheet = ss.getSheetByName(name);
  if (!sheet) {
    sheet = ss.insertSheet(name);
  }
  return sheet;
}

function setupHeaders() {
  // ── Responses sheet ─────────────────────────────────────
  const rSheet = getOrCreateSheet(SHEET_NAME);
  if (rSheet.getLastRow() === 0) {
    const rHeaders = [
      "Participant_ID", "Timestamp",
      // Demographics
      "Age", "Gender", "Education", "Mother_Tongue",
      "Handedness", "Years_Education",
      // BFI raw (44 items)
      ...Array.from({length: 44}, (_, i) => `BFI_${i+1}`),
      // MBTI raw (16 items)
      ...Array.from({length: 16}, (_, i) => `MBTI_${i+1}`),
      // Notes
      "Handwriting_Notes"
    ];
    rSheet.appendRow(rHeaders);
    rSheet.getRange(1, 1, 1, rHeaders.length)
          .setBackground("#1a3a5c").setFontColor("white")
          .setFontWeight("bold");
    rSheet.setFrozenRows(1);
  }

  // ── Scores sheet ────────────────────────────────────────
  const sSheet = getOrCreateSheet(SHEET_SCORES);
  if (sSheet.getLastRow() === 0) {
    const sHeaders = [
      "Participant_ID", "Timestamp",
      "Age", "Gender", "Education", "Handedness",
      // BFI scores
      "BFI_E", "BFI_A", "BFI_C", "BFI_N", "BFI_O",
      "BFI_E_pct", "BFI_A_pct", "BFI_C_pct", "BFI_N_pct", "BFI_O_pct",
      // BFI labels
      "Label_E", "Label_A", "Label_C", "Label_N", "Label_O",
      // MBTI
      "MBTI_EI", "MBTI_SN", "MBTI_TF", "MBTI_JP", "MBTI_Type",
      // Quality
      "Completion_Time_Sec"
    ];
    sSheet.appendRow(sHeaders);
    sSheet.getRange(1, 1, 1, sHeaders.length)
          .setBackground("#1a3a5c").setFontColor("white")
          .setFontWeight("bold");
    sSheet.setFrozenRows(1);
  }
}

// ── Generate Participant ID ────────────────────────────────────
function generatePID() {
  const chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
  let id = "P";
  for (let i = 0; i < 6; i++) {
    id += chars[Math.floor(Math.random() * chars.length)];
  }
  return id;
}

// ── BFI Scoring ───────────────────────────────────────────────
// (item_index_0based, dimension, reverse)
const BFI_KEY = [
  [0,"E",false],[1,"A",true],[2,"C",false],[3,"N",false],[4,"O",false],
  [5,"E",true],[6,"A",false],[7,"C",true],[8,"N",true],[9,"O",false],
  [10,"E",false],[11,"A",true],[12,"C",false],[13,"N",false],[14,"O",false],
  [15,"E",false],[16,"A",false],[17,"C",true],[18,"N",false],[19,"O",false],
  [20,"E",true],[21,"A",false],[22,"C",true],[23,"N",true],[24,"O",false],
  [25,"E",false],[26,"A",true],[27,"C",false],[28,"N",false],[29,"O",false],
  [30,"E",true],[31,"A",false],[32,"C",false],[33,"N",true],[34,"O",true],
  [35,"E",false],[36,"A",true],[37,"C",false],[38,"N",false],[39,"O",false],
  [40,"O",true],[41,"A",false],[42,"C",true],[43,"O",false]
];

function scoreBFI(responses) {
  // responses: array of 44 integers (1–5)
  const sums   = {E:0,A:0,C:0,N:0,O:0};
  const counts = {E:0,A:0,C:0,N:0,O:0};
  BFI_KEY.forEach(([idx, dim, rev]) => {
    const raw = parseInt(responses[idx]);
    if (isNaN(raw)) return;
    const val = rev ? (6 - raw) : raw;
    sums[dim]   += val;
    counts[dim] += 1;
  });
  const means = {};
  const pcts  = {};
  const labels = {};
  "EACNO".split("").forEach(d => {
    const m = counts[d] > 0 ? sums[d] / counts[d] : null;
    means[d]  = m !== null ? Math.round(m * 1000) / 1000 : "";
    pcts[d]   = m !== null ? Math.round((m - 1) / 4 * 100 * 10) / 10 : "";
    labels[d] = m !== null ? (m >= 3 ? "High" : "Low") : "";
  });
  return { means, pcts, labels };
}

// ── MBTI Scoring ──────────────────────────────────────────────
// (index_0based, dichotomy, second_pole_if_agree)
const MBTI_KEY = [
  [0,"EI","I"],[1,"EI","I"],[2,"EI","E"],[3,"EI","E"],
  [4,"SN","N"],[5,"SN","N"],[6,"SN","S"],[7,"SN","N"],
  [8,"TF","F"],[9,"TF","F"],[10,"TF","T"],[11,"TF","T"],
  [12,"JP","P"],[13,"JP","P"],[14,"JP","J"],[15,"JP","J"]
];

function scoreMBTI(responses) {
  // responses: array of 16 strings ("Agree"/"Disagree")
  const counts = {E:0,I:0,S:0,N:0,T:0,F:0,J:0,P:0};
  MBTI_KEY.forEach(([idx, dim, secondPole]) => {
    const ans = responses[idx];
    if (!ans) return;
    const firstPole = dim[0];
    const sPole     = dim[1];
    if (ans === "Disagree") counts[firstPole]++;
    else                    counts[sPole]++;
  });
  const result = {};
  [["E","I"],["S","N"],["T","F"],["J","P"]].forEach(([a,b]) => {
    result[`${a}${b}`] = counts[a] >= counts[b] ? a : b;
  });
  result.type = result["EI"] + result["SN"] + result["TF"] + result["JP"];
  return result;
}

// ── Main Submit Handler ───────────────────────────────────────
function submitSurvey(data) {
  const lock = LockService.getScriptLock();
  try {
    lock.waitLock(20000);          // avoid row collisions when many people submit
    validate_(data);
    setupHeaders();

    const pid       = /^P[A-Z0-9]{6}$/.test(data.pid || "") ? data.pid : generatePID();
    const timestamp = new Date().toISOString();

    // ── Score ──────────────────────────────────────────────
    const bfi  = scoreBFI(data.bfi);
    const mbti = scoreMBTI(data.mbti);

    // ── Save raw responses ─────────────────────────────────
    const rSheet = getOrCreateSheet(SHEET_NAME);
    const rawRow = [
      pid, timestamp,
      data.age, data.gender, data.education,
      data.mother_tongue, data.handedness, data.years_edu,
      ...data.bfi,
      ...data.mbti,
      data.notes || ""
    ];
    rSheet.appendRow(rawRow);

    // ── Save computed scores ───────────────────────────────
    const sSheet = getOrCreateSheet(SHEET_SCORES);
    const scoreRow = [
      pid, timestamp,
      data.age, data.gender, data.education, data.handedness,
      bfi.means.E, bfi.means.A, bfi.means.C, bfi.means.N, bfi.means.O,
      bfi.pcts.E,  bfi.pcts.A,  bfi.pcts.C,  bfi.pcts.N,  bfi.pcts.O,
      bfi.labels.E, bfi.labels.A, bfi.labels.C, bfi.labels.N, bfi.labels.O,
      mbti["EI"], mbti["SN"], mbti["TF"], mbti["JP"], mbti.type,
      data.completion_time || ""
    ];
    sSheet.appendRow(scoreRow);

    // ── Return result to client ────────────────────────────
    return {
      success: true,
      pid:     pid,
      bfi:     bfi,
      mbti:    mbti
    };

  } catch (err) {
    return { success: false, error: err.message };
  } finally {
    try { lock.releaseLock(); } catch (e) {}
  }
}

// Reject malformed / junk submissions (the endpoint is public)
function validate_(d) {
  if (!Array.isArray(d.bfi) || d.bfi.length !== 44 ||
      !d.bfi.every(v => Number.isInteger(v) && v >= 1 && v <= 5))
    throw new Error("Invalid BFI responses");
  if (!Array.isArray(d.mbti) || d.mbti.length !== 16 ||
      !d.mbti.every(v => v === "Agree" || v === "Disagree"))
    throw new Error("Invalid MBTI responses");
  const age = Number(d.age);
  if (!(age >= 10 && age <= 100)) throw new Error("Invalid age");
  ["gender","education","handedness"].forEach(k => {
    if (!d[k] || String(d[k]).length > 60) throw new Error("Invalid " + k);
  });
  if (String(d.notes || "").length > 1000) throw new Error("Notes too long");
}

// ── Admin: get summary stats ───────────────────────────────────
function getAdminStats(password) {
  const real = getAdminPassword_();
  if (!real || password !== real) {
    return { error: "Incorrect password" };
  }
  const sheet = getOrCreateSheet(SHEET_SCORES);
  const data  = sheet.getDataRange().getValues();
  if (data.length <= 1) return { count: 0, rows: [] };

  const headers = data[0];
  const rows    = data.slice(1).map(row => {
    const obj = {};
    headers.forEach((h, i) => obj[h] = row[i]);
    return obj;
  });

  // Quick stats
  const mbtiCounts = {};
  rows.forEach(r => {
    const t = r["MBTI_Type"] || "?";
    mbtiCounts[t] = (mbtiCounts[t] || 0) + 1;
  });

  return {
    count:       rows.length,
    mbtiCounts:  mbtiCounts,
    recentPIDs:  rows.slice(-10).map(r => ({
      pid:   r["Participant_ID"],
      time:  r["Timestamp"],
      mbti:  r["MBTI_Type"],
      e:     r["BFI_E_pct"],
      a:     r["BFI_A_pct"],
      c:     r["BFI_C_pct"],
      n:     r["BFI_N_pct"],
      o:     r["BFI_O_pct"],
    }))
  };
}

// Numbers in the project film: 1B transfer study, Supplement Tables E1 & E4.
// Deliberately separate from the 6B results; the last two-view PSNR is NOT the peak.
const study = {
  images: [9.2, 18.4, 36.8, 55.2, 73.6],
  metrics: [
    [
      "recon",
      "Camera pose",
      "TDX · Pose ATE",
      "↓",
      "#f1f2ed",
      3,
      [0.113, 0.091, 0.076, 0.068, 0.065],
    ],
    [
      "tracking",
      "Motion tracking",
      "WorldTrack · Dynamic APD",
      "↑",
      "#81e8de",
      1,
      [71.6, 72.2, 73.6, 74.0, 74.9],
    ],
    [
      "grounding",
      "Language grounding",
      "ScanRefer · Acc@0.25",
      "↑",
      "#f2b375",
      1,
      [30.5, 31.3, 33.2, 34.6, 35.0],
    ],
    [
      "navigation",
      "Navigation",
      "TartanDrive 2.0 · Open-loop score",
      "↓",
      "#94efb8",
      3,
      [1.226, 1.221, 1.19, 1.182, 1.16],
    ],
    [
      "synthesis",
      "View synthesis",
      "TDX · 2-view PSNR (dB)",
      "↑",
      "#e289d9",
      2,
      [18.69, 19.67, 19.73, 19.93, 19.85],
    ],
  ],
};

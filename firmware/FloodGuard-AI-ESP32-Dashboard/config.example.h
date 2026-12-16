#pragma once
// Copy this file into the ESP32 sketch folder, rename it to config.h,
// and fill in your own values. Do not share config.h publicly.
//
// Wi-Fi must be 2.4 GHz (ESP32 does not support 5 GHz).
// Supabase values: Dashboard -> Project Settings -> API Keys.
// Use the PUBLISHABLE key (sb_publishable_..., formerly "anon") only.
// NEVER the secret / service_role key here.

#define WIFI_SSID "YOUR_WIFI_NAME"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"

#define SUPABASE_URL "https://YOUR_PROJECT_REF.supabase.co"
#define SUPABASE_ANON_KEY "sb_publishable_YOUR_KEY"

#define DEVICE_ID "floodguard-01"
#define SUPABASE_UPLOAD_INTERVAL_MS 5000

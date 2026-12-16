-- FloodGuard AI - Supabase schema
-- Paste this whole file into Supabase Dashboard -> SQL Editor -> Run.

create table if not exists public.readings (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  device_id text not null,
  mode text not null check (mode in ('simulation', 'electrode')),
  level_cm numeric not null,
  electrode_cm numeric,
  electrodes jsonb,
  fault boolean not null default false,
  rain_mm_hr numeric,
  blockage_pct numeric,
  inflow_l_min numeric,
  drain_flow_l_min numeric,
  rate_cm_min numeric,
  ml_class int check (ml_class in (0, 1, 2)),
  ml_status text check (ml_status in ('SAFE', 'WATCH', 'DANGER', 'FAULT')),
  ml_minutes numeric,
  barrier text check (barrier in ('OPEN', 'CLOSED')),
  risk_score int
);

create index if not exists readings_created_at_idx
  on public.readings (created_at desc);
create index if not exists readings_device_time_idx
  on public.readings (device_id, created_at desc);

create table if not exists public.training_runs (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  model_version text not null,
  synthetic_rows int not null default 0,
  real_rows int not null default 0,
  accuracy numeric,
  minutes_mae numeric,
  notes text
);

-- Data API grants (required since Supabase stopped auto-exposing new
-- public tables on 30 Oct 2026; grants are separate from RLS).
-- Least privilege: ESP32 (anon/publishable) inserts readings only;
-- the laptop training script (service_role/secret) reads readings and
-- inserts training_runs. Identity columns need no sequence grant.
grant insert on public.readings to anon;
grant select on public.readings to service_role;
grant insert on public.training_runs to service_role;

alter table public.readings enable row level security;
alter table public.training_runs enable row level security;

-- ESP32 uses the ANON key. It may ONLY insert readings for this device.
-- It cannot read, update or delete anything. Never put the
-- service_role key on the ESP32.
drop policy if exists "esp32 can insert readings" on public.readings;
create policy "esp32 can insert readings"
  on public.readings
  for insert
  to anon
  with check (device_id = 'floodguard-01');

-- Optional, for a public live demo page only: allow anyone to READ
-- readings. Leave commented out unless you build a cloud dashboard.
-- drop policy if exists "public can read readings" on public.readings;
-- create policy "public can read readings"
--   on public.readings for select to anon using (true);

-- training_runs has no anon policies: only the dashboard / service_role
-- key (used by the training script on your laptop) can access it.

-- Optional: enable Realtime so a web page can subscribe to new rows.
-- alter publication supabase_realtime add table public.readings;

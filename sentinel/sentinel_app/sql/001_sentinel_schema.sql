-- =============================================================================
-- SENTINEL | Esquema reproducible y políticas RLS para Supabase (PostgreSQL)
-- =============================================================================
-- Ejecutar este archivo en el SQL Editor de tu proyecto Supabase.
-- Principios de seguridad:
--   1. No se desactiva RLS en ninguna tabla.
--   2. No se requiere service_role key para la operación normal.
--   3. Usuarios anónimos (anon) no tienen permisos de lectura ni escritura.
--   4. Solo usuarios autenticados registrados como operadores activos (por
--      app_metadata.role = 'operator' o tabla public.sentinel_operators)
--      pueden registrar, consultar y verificar reportes.
-- =============================================================================

-- 1. Tabla de operadores autorizados (gestionada solo desde SQL Editor / admin)
create table if not exists public.sentinel_operators (
    user_id uuid primary key references auth.users(id) on delete cascade,
    display_name text not null,
    email text,
    is_active boolean not null default true,
    created_at timestamptz not null default now()
);

alter table public.sentinel_operators enable row level security;

drop policy if exists "operators_read_own_profile" on public.sentinel_operators;
create policy "operators_read_own_profile"
    on public.sentinel_operators
    for select
    to authenticated
    using (auth.uid() = user_id);

-- 2. Función auxiliar para validar rol de operador en políticas RLS
create or replace function public.is_sentinel_operator()
returns boolean
language sql
stable
security definer
set search_path = public
as $$
    select (
        coalesce((auth.jwt() -> 'app_metadata' ->> 'role'), '') = 'operator'
        or exists (
            select 1
            from public.sentinel_operators op
            where op.user_id = auth.uid()
              and op.is_active = true
        )
    );
$$;

-- 3. Tabla principal de reportes analizados
create table if not exists public.sentinel_reports (
    id text primary key,
    created_at timestamptz not null default now(),
    created_by uuid not null default auth.uid(),
    event_time timestamptz null,
    lat double precision null check (lat is null or (lat >= -90 and lat <= 90)),
    lon double precision null check (lon is null or (lon >= -180 and lon <= 180)),
    constraint chk_sentinel_coords_pair check (
        (lat is null and lon is null) or (lat is not null and lon is not null)
    ),
    input_summary jsonb not null default '{}'::jsonb,
    modalities_executed jsonb not null default '[]'::jsonb,
    modalities_skipped jsonb not null default '[]'::jsonb,
    modality_results jsonb not null default '[]'::jsonb,
    fusion_summary jsonb not null default '{}'::jsonb,
    weather_context jsonb null,
    experimental_priority text not null default 'informativa',
    verification_status text not null default 'pendiente' check (
        verification_status in ('pendiente', 'confirmado', 'descartado', 'requiere_mas_informacion')
    ),
    verified_by uuid null,
    verified_by_name text null,
    verified_at timestamptz null,
    operator_note text null,
    model_manifest jsonb not null default '{}'::jsonb
);

create index if not exists idx_sentinel_reports_created_at
    on public.sentinel_reports (created_at desc);

create index if not exists idx_sentinel_reports_verification
    on public.sentinel_reports (verification_status);

create index if not exists idx_sentinel_reports_coords
    on public.sentinel_reports (lat, lon)
    where lat is not null and lon is not null;

alter table public.sentinel_reports enable row level security;

drop policy if exists "operators_select_reports" on public.sentinel_reports;
create policy "operators_select_reports"
    on public.sentinel_reports
    for select
    to authenticated
    using (public.is_sentinel_operator());

drop policy if exists "operators_insert_pending_reports" on public.sentinel_reports;
create policy "operators_insert_pending_reports"
    on public.sentinel_reports
    for insert
    to authenticated
    with check (
        public.is_sentinel_operator()
        and verification_status = 'pendiente'
        and created_by = auth.uid()
    );

drop policy if exists "operators_update_reports" on public.sentinel_reports;
create policy "operators_update_reports"
    on public.sentinel_reports
    for update
    to authenticated
    using (public.is_sentinel_operator())
    with check (public.is_sentinel_operator());

-- 4. Bitácora auditable de cambios de verificación
create table if not exists public.sentinel_report_audits (
    id bigint generated always as identity primary key,
    report_id text not null references public.sentinel_reports(id) on delete cascade,
    changed_at timestamptz not null default now(),
    operator_id uuid not null default auth.uid(),
    operator_name text not null,
    previous_status text not null,
    new_status text not null check (
        new_status in ('pendiente', 'confirmado', 'descartado', 'requiere_mas_informacion')
    ),
    note text null
);

create index if not exists idx_sentinel_audits_report_id
    on public.sentinel_report_audits (report_id, changed_at desc);

alter table public.sentinel_report_audits enable row level security;

drop policy if exists "operators_select_audits" on public.sentinel_report_audits;
create policy "operators_select_audits"
    on public.sentinel_report_audits
    for select
    to authenticated
    using (public.is_sentinel_operator());

drop policy if exists "operators_insert_audits" on public.sentinel_report_audits;
create policy "operators_insert_audits"
    on public.sentinel_report_audits
    for insert
    to authenticated
    with check (
        public.is_sentinel_operator()
        and operator_id = auth.uid()
    );

-- 5. Privilegios explícitos: anónimos sin acceso; autenticados sujetos a RLS
revoke all on public.sentinel_operators from anon;
revoke all on public.sentinel_reports from anon;
revoke all on public.sentinel_report_audits from anon;

grant usage on schema public to authenticated;
grant select on public.sentinel_operators to authenticated;
grant select, insert, update on public.sentinel_reports to authenticated;
grant select, insert on public.sentinel_report_audits to authenticated;
grant usage, select on all sequences in schema public to authenticated;

-- =============================================================================
-- Alta manual de un operador (ejemplo; reemplazar UUID y correo reales):
-- 1) Crear usuario en Supabase Dashboard -> Authentication -> Users -> Add user
-- 2) Ejecutar:
--    insert into public.sentinel_operators (user_id, display_name, email)
--    values ('00000000-0000-0000-0000-000000000000', 'Operador Junin', 'operador@ejemplo.edu.pe')
--    on conflict (user_id) do update set is_active = true, display_name = excluded.display_name;
-- =============================================================================

-- Rename the indicator "extractable pottassium" (typo) to "extractable potassium" (2026-12-28).
--
-- The utility xlsx (indicator.xlsx), the ML settings seed files and the default transform files are corrected in
-- xspatula_ai4sh, xspatula_lucas (+ synthetic_dataset) and xspatula_xspectre. This updates an existing database.
-- The alias k-ext is unchanged; imports and jobs that use the alias need no change.
--
-- Run once per database, as the table owner, e.g.:
--   psql -h localhost -U karttur -d ai4sh     -v ON_ERROR_STOP=1 -f rename_indicator_pottassium_20261228.sql
--   psql -h localhost -U karttur -d lucas     -v ON_ERROR_STOP=1 -f rename_indicator_pottassium_20261228.sql
--   psql -h localhost -U karttur -d synthetic -v ON_ERROR_STOP=1 -f rename_indicator_pottassium_20261228.sql
-- Idempotent. The UPDATE is recorded by the audit triggers (observation_utility: INSERT/UPDATE/DELETE).

BEGIN;

-- 1. The indicator. Measurements, provision_indicator and the ML indicator_transformation/standardisation rows refer to
--    it by id, so they follow automatically.
UPDATE observation_utility.indicator
SET name = 'extractable potassium'
WHERE name = 'extractable pottassium'
  AND NOT EXISTS (SELECT 1 FROM observation_utility.indicator WHERE name = 'extractable potassium');

SELECT id, name, alias FROM observation_utility.indicator WHERE alias = 'k-ext';

-- 2. The ML settings sets that carry the name as a JSON key (transformation/standardisation "standard"). Only the
--    stored copy of the content: at run time these families are built from the per-indicator rows, by id. The
--    content_hash of the seed files was recomputed; here it is left, as it is not used for these families.
DO $$
BEGIN
    IF to_regclass('ml_setting.parameter_set') IS NOT NULL THEN
        UPDATE ml_setting.parameter_set
        SET content = replace(content::text, '"extractable pottassium"', '"extractable potassium"')::jsonb
        WHERE content::text LIKE '%"extractable pottassium"%';
        RAISE NOTICE 'ml_setting.parameter_set rows renamed: %',
            (SELECT count(*) FROM ml_setting.parameter_set WHERE content::text LIKE '%"extractable potassium"%');
    END IF;
END $$;

COMMIT;

-- Saturated paste EC gets its own indicator ec-e; the Veltia bulk density row is removed (2026-12-30).
--
-- 1. Veltia and i-bec measure EC in a saturated paste extract (ECe), not EC 1:5 as Agrolab does (ec iso 11265:1994).
--    The two cannot be translated by one factor, so ECe is now its own indicator `ec-e` (electrical conductivity
--    saturated paste). A default harmonised select then keeps ECe native, without the skip prompt.
--    This moves the existing ai4sh veltia / ai4sh ibec EC measurements from `ec` to `ec-e` and deletes their old
--    provision_indicator rows (ec). Agrolab EC stays `ec`.
-- 2. ai4sh veltia / bulk density: Veltia's BD equals the cylinder BD and is not imported, so the row is deleted
--    (only while no Veltia BD measurement exists).
--
-- Run AFTER the utility insert (the indicator ec-e and the new provision_indicator rows must exist), as the table owner:
--   psql -h localhost -U karttur -d ai4sh -v ON_ERROR_STOP=1 -f move_ec_saturated_paste_20261230.sql
-- Idempotent. The changes are recorded by the audit triggers.

BEGIN;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM observation_utility.provision_indicator AS PI
        INNER JOIN observation_utility.provision AS P ON P.id = PI.provision_id
        INNER JOIN observation_utility.indicator AS I ON I.id = PI.indicator_id
        WHERE I.alias = 'ec-e' AND P.name IN ('ai4sh veltia', 'ai4sh ibec')
        HAVING count(*) = 2) THEN
        RAISE EXCEPTION 'ec-e provision_indicator rows for ai4sh veltia and ai4sh ibec are missing - run the utility insert first';
    END IF;
END $$;

-- 1a. Move the Veltia and i-bec EC measurements to ec-e
UPDATE observation.observation_measurement AS OOM
SET indicator_id = (SELECT id FROM observation_utility.indicator WHERE alias = 'ec-e')
FROM observation.observation AS OO, observation.observation_log AS OOL, observation_utility.provision AS P
WHERE OOM.observation_id = OO.id AND OO.observation_log_id = OOL.id AND OOL.provision_id = P.id
  AND P.name IN ('ai4sh veltia', 'ai4sh ibec')
  AND OOM.indicator_id = (SELECT id FROM observation_utility.indicator WHERE alias = 'ec');

-- 1b. Their old provision_indicator rows (ec), once no measurement uses them
DELETE FROM observation_utility.provision_indicator AS PI
USING observation_utility.provision AS P, observation_utility.indicator AS I
WHERE PI.provision_id = P.id AND PI.indicator_id = I.id
  AND P.name IN ('ai4sh veltia', 'ai4sh ibec') AND I.alias = 'ec'
  AND NOT EXISTS (
      SELECT 1 FROM observation.observation_measurement AS OOM
      INNER JOIN observation.observation AS OO ON OO.id = OOM.observation_id
      INNER JOIN observation.observation_log AS OOL ON OOL.id = OO.observation_log_id
      WHERE OOL.provision_id = P.id AND OOM.indicator_id = I.id);

-- 2. ai4sh veltia / bulk density
DELETE FROM observation_utility.provision_indicator AS PI
USING observation_utility.provision AS P, observation_utility.indicator AS I
WHERE PI.provision_id = P.id AND PI.indicator_id = I.id
  AND P.name = 'ai4sh veltia' AND I.alias = 'bulk density'
  AND NOT EXISTS (
      SELECT 1 FROM observation.observation_measurement AS OOM
      INNER JOIN observation.observation AS OO ON OO.id = OOM.observation_id
      INNER JOIN observation.observation_log AS OOL ON OOL.id = OO.observation_log_id
      WHERE OOL.provision_id = P.id AND OOM.indicator_id = I.id);

COMMIT;

-- Check: EC measurements per provision and indicator (expected: agrolab ec 347, ibec ec-e 67, veltia ec-e 28)
SELECT P.name AS provision, I.alias AS indicator, count(*) AS n
FROM observation.observation_measurement AS OOM
INNER JOIN observation.observation AS OO ON OO.id = OOM.observation_id
INNER JOIN observation.observation_log AS OOL ON OOL.id = OO.observation_log_id
INNER JOIN observation_utility.provision AS P ON P.id = OOL.provision_id
INNER JOIN observation_utility.indicator AS I ON I.id = OOM.indicator_id
WHERE I.alias IN ('ec', 'ec-e')
GROUP BY 1, 2 ORDER BY 1, 2;

-- Check: the provision_indicator rows (expected: veltia/ibec ec-e only, no veltia bulk density)
SELECT P.name AS provision, I.alias AS indicator, AM.name AS analysis_method, U.name AS unit
FROM observation_utility.provision_indicator AS PI
INNER JOIN observation_utility.provision AS P ON P.id = PI.provision_id
INNER JOIN observation_utility.indicator AS I ON I.id = PI.indicator_id
LEFT JOIN observation_utility.analysis_method AS AM ON AM.id = PI.analysis_method_id
LEFT JOIN observation_utility.unit AS U ON U.id = PI.unit_id
WHERE P.name IN ('ai4sh veltia', 'ai4sh ibec') AND I.alias IN ('ec', 'ec-e', 'bulk density')
ORDER BY 1, 2;

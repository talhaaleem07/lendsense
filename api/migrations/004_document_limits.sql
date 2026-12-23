-- LendSense P2a additive migration: relax hardcoded 2MB / 3-page CHECK constraints on documents
-- so production mode can accept env-configured upload limits (default 5MB / 10 pages, up to 50MB / 100 pages).

DO $$
DECLARE
    r RECORD;
BEGIN
    FOR r IN
        SELECT conname
        FROM pg_constraint c
        JOIN pg_class t ON c.conrelid = t.oid
        JOIN pg_namespace n ON t.relnamespace = n.oid
        WHERE n.nspname = '{SCHEMA}'
          AND t.relname = 'documents'
          AND c.contype = 'c'
          AND (
              pg_get_constraintdef(c.oid) LIKE '%size_bytes%'
              OR pg_get_constraintdef(c.oid) LIKE '%page_count%'
              OR pg_get_constraintdef(c.oid) LIKE '%octet_length(content)%'
          )
    LOOP
        EXECUTE format('ALTER TABLE {SCHEMA}.documents DROP CONSTRAINT IF EXISTS %I', r.conname);
    END LOOP;
END $$;

ALTER TABLE {SCHEMA}.documents
    ADD CONSTRAINT chk_{SCHEMA}_documents_size_bytes CHECK (size_bytes >= 1 AND size_bytes <= 52428800),
    ADD CONSTRAINT chk_{SCHEMA}_documents_page_count CHECK (page_count >= 1 AND page_count <= 100),
    ADD CONSTRAINT chk_{SCHEMA}_documents_content_len CHECK (octet_length(content) >= 1 AND octet_length(content) <= 52428800);

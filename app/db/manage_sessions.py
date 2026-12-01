"""
Owner / Admin CLI to inspect visitor sessions, uploaded document metadata,
and query logs directly from the codebase, or wipe Pinecone vectors / session data.

Usage:
    python -m app.db.manage_sessions list [--limit 50]
    python -m app.db.manage_sessions inspect <session_id>
    python -m app.db.manage_sessions delete <session_id>
    python -m app.db.manage_sessions cleanup
    python -m app.db.manage_sessions pinecone-stats
    python -m app.db.manage_sessions wipe-pinecone [--yes] [--pinecone-only] [--purge-db]
"""

import argparse
import json
import sys

from app.db.database import init_db
from app.services.cleanup_service import CleanupService
from app.services.session_service import SessionService
from app.vectorstore.pinecone import PineconeManager


def cmd_list(limit: int) -> int:
    init_db()
    svc = SessionService()
    sessions = svc.list_sessions(limit=limit)
    if not sessions:
        print("No recorded sessions found.")
        return 0

    print(f"Found {len(sessions)} session(s) (newest first):\n")
    for s in sessions:
        status = "CLEANED/EXPIRED" if s["storage_cleaned"] else "ACTIVE"
        print(
            f"- {s['session_id']} | IP={s['ip_address']} | "
            f"Started={s['created_at']} | Docs={s['doc_count']} | "
            f"Queries={s['query_count']} | Status={status}"
        )
    return 0


def cmd_inspect(session_id: str) -> int:
    init_db()
    svc = SessionService()
    details = svc.get_session_details(session_id)
    if not details:
        print(f"Session '{session_id}' not found.")
        return 1

    print("=== Session Info ===")
    print(f"Session ID   : {details['session_id']}")
    print(f"IP Address   : {details['ip_address']}")
    print(f"User-Agent   : {details['user_agent'] or '(unknown)'}")
    print(f"Timezone     : {details['timezone'] or '(unknown)'}")
    print(f"Created At   : {details['created_at']}")
    print(f"Last Active  : {details['last_active_at']}")
    print(f"Expires At   : {details['expires_at']}")
    print(f"Storage Purged: {details['storage_cleaned']}")

    print(f"\n=== Uploaded Documents ({len(details['documents'])}) ===")
    for d in details["documents"]:
        print(
            f"  * {d['file_name']} ({d['file_type']}, {d['doc_type']}, "
            f"discipline={d['discipline']}, chunks={d['chunk_count']}) @ {d['uploaded_at']}"
        )

    print(f"\n=== Questions Asked ({len(details['queries'])}) ===")
    for q in details["queries"]:
        try:
            srcs = [s.get("source") for s in json.loads(q["sources_json"] or "[]") if s.get("source")]
        except Exception:
            srcs = []
        print(f"  [{q['created_at']}] ({q['route']}) Q: {q['question']}")
        if srcs:
            print(f"     Sources: {', '.join(srcs)}")
        if q["answer_preview"]:
            preview = q["answer_preview"].replace("\n", " ")[:180]
            print(f"     Answer : {preview}")
    return 0


def cmd_delete(session_id: str) -> int:
    init_db()
    svc = SessionService()
    cleanup = CleanupService(session_service=svc)

    cleanup.purge_session_storage(session_id)
    deleted = svc.delete_session_record(session_id)
    if not deleted:
        print(f"Session '{session_id}' was not in DB (local/vector purge still attempted).")
        return 1
    print(f"Deleted session '{session_id}' from DB, local disk, BM25, and Pinecone.")
    return 0


def cmd_cleanup() -> int:
    init_db()
    cleanup = CleanupService()
    count = cleanup.cleanup_expired_sessions(force=True)
    print(f"Cleaned up {count} expired session(s).")
    return 0


def cmd_pinecone_stats() -> int:
    vs = PineconeManager()
    stats = vs.get_index_stats()
    print(f"Pinecone Index       : {stats['index_name']}")
    print(f"Total Vector Count   : {stats['total_vector_count']}")
    if stats["namespaces"]:
        print("Namespaces:")
        for ns, count in stats["namespaces"].items():
            print(f"  - {ns or '(default)'}: {count} vector(s)")
    else:
        print("Namespaces           : (empty)")
    return 0


def cmd_wipe_pinecone(
    yes: bool = False,
    pinecone_only: bool = False,
    purge_db: bool = False,
) -> int:
    init_db()
    vs = PineconeManager()
    stats = vs.get_index_stats()
    print(
        f"About to WIPE ALL vectors from Pinecone index '{stats['index_name']}' "
        f"(total vectors: {stats['total_vector_count']})."
    )
    if not yes:
        confirm = input("Type 'WIPE' to confirm: ").strip()
        if confirm != "WIPE":
            print("Aborted.")
            return 1

    cleanup = CleanupService()
    res = cleanup.wipe_all_pinecone_and_active_storage(
        vector_store=vs,
        include_local=not pinecone_only,
        purge_db=purge_db,
    )
    print(
        f"Pinecone wiped: deleted {res['deleted_vector_count']} vector(s) across "
        f"{', '.join(res['cleared_namespaces'])}."
    )
    if not pinecone_only:
        print(
            f"Synced local storage: removed {res['local_upload_entries_removed']} upload entry(ies), "
            f"cleared {res['bm25_indexes_cleared']} BM25 index(es), "
            f"updated {res['db_sessions_affected']} DB session(s) (db_purged={res['db_purged']})."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TYRION-2.0 Session Audit & Pinecone Admin CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List recent sessions with IP, docs count, and query count")
    p_list.add_argument("--limit", type=int, default=50)

    p_inspect = sub.add_parser("inspect", help="Inspect one session's metadata, documents, and questions")
    p_inspect.add_argument("session_id")

    p_del = sub.add_parser("delete", help="Delete one session from DB, disk, BM25, and Pinecone")
    p_del.add_argument("session_id")

    sub.add_parser("cleanup", help="Purge expired sessions' storage and Pinecone vectors")

    sub.add_parser("pinecone-stats", help="Show total vectors and namespaces in the Pinecone index")

    p_wipe = sub.add_parser("wipe-pinecone", help="Admin: delete ALL indexed vectors from Pinecone")
    p_wipe.add_argument("--yes", action="store_true", help="Skip interactive 'WIPE' confirmation prompt")
    p_wipe.add_argument("--pinecone-only", action="store_true", help="Wipe Pinecone only without clearing local uploads/BM25")
    p_wipe.add_argument("--purge-db", action="store_true", help="Also delete all DB session/document/query audit logs")

    args = parser.parse_args(argv)
    if args.command == "list":
        return cmd_list(args.limit)
    if args.command == "inspect":
        return cmd_inspect(args.session_id)
    if args.command == "delete":
        return cmd_delete(args.session_id)
    if args.command == "cleanup":
        return cmd_cleanup()
    if args.command == "pinecone-stats":
        return cmd_pinecone_stats()
    if args.command == "wipe-pinecone":
        return cmd_wipe_pinecone(
            yes=args.yes,
            pinecone_only=args.pinecone_only,
            purge_db=args.purge_db,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())

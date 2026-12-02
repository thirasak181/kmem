# KMem Project Audit

**วันที่ตรวจ:** 2026-12-03
**ขอบเขต:** README, pyproject, license, agent instructions, implementation plan, source ทั้งหมดใน `src/kmem/`, tests ทั้งหมด และ Git history ที่ checkout นี้มองเห็น
**ข้อจำกัด:** เป็นการตรวจโค้ดและทดสอบในเครื่อง ไม่ใช่ penetration test; ไม่มีการเชื่อมต่อหรือ push ไป GitHub

## สรุป

โครงการทำงานได้ในโหมดพื้นฐานและ build เป็น wheel/sdist ได้ แต่ยังไม่ควรอ้างว่า “ปลอดภัยครบถ้วน” หรือพร้อมใช้งาน production โดยไม่ระบุข้อจำกัด มีประเด็นที่ควรจัดการก่อน merge โดยเฉพาะ helper ที่เปลี่ยน permission ของโฟลเดอร์ที่ผู้ใช้ส่งเข้ามา, การตรวจ secrets ที่ไม่ครอบคลุมทุก field และการคำนวณ content hash ที่ทำให้สถานะ vector stale ผิดได้เมื่อมี newline

**คำตอบเรื่อง dependency:** ผู้ใช้ที่ไม่มี optional dependencies ยังใช้ core CLI/FTS5 ได้ ถ้ามี Python 3.11+ และ SQLite ที่เปิด FTS5 ไว้; ไม่ต้องติดตั้ง ONNX หรือ MCP สำหรับโหมดนี้ แต่เมื่อเรียก `embed` หรือ MCP โดยไม่มี extras จะได้ `ModuleNotFoundError` ที่ยังไม่มีคำแนะนำแก้ไขแบบเป็นมิตร และ vector mode ยังต้องเตรียม model weights เอง

## ผลตรวจและลำดับความสำคัญ

| ระดับ | ประเด็น | หลักฐานและผลกระทบ |
|---|---|---|
| **สูง** | เปลี่ยน permission ของ parent directory ที่ผู้ใช้กำหนด | [`ensure_secure_dir`](src/kmem/config.py#L80) เรียก `chmod(0700)` กับ path โดยไม่มีเงื่อนไข และ [`KnowledgeStore`](src/kmem/storage.py#L29) ส่ง `db_path.parent` เข้าไป ส่วน [`save_config`](src/kmem/config.py#L151) ทำแบบเดียวกันกับโฟลเดอร์ config หากตั้ง DB เป็น `/tmp/knowledge.db` หรือชี้ไปยังโฟลเดอร์ที่ใช้ร่วมกัน ระบบอาจเปลี่ยน permission ของโฟลเดอร์นั้นทั้งโฟลเดอร์ได้ ทดสอบกับโฟลเดอร์ชั่วคราวที่เริ่ม `0755` แล้วพบว่ากลายเป็น `0700` หลังเปิด store |
| **กลาง** | content hash มี field boundary กำกวม | [`compute_content_hash`](src/kmem/storage.py#L18) ต่อ summary, content และ tags ด้วย newline โดยไม่ escape/serialize ขอบเขต ตัวอย่าง `summary="a\nb", content="c"` กับ `summary="a", content="b\nc"` ให้ hash เดียวกันได้ เมื่อเนื้อหาเปลี่ยน vector เก่าอาจถูกนับเป็น embedded แทน stale และผล hybrid search ใช้ vector ที่ไม่ตรงกับเนื้อหาปัจจุบัน |
| **กลาง** | secret guard ไม่ตรวจ tags หรือ file path | [`KnowledgeService.put`](src/kmem/search.py#L75) ตรวจเฉพาะ summary/content ตามเอกสาร แต่ tags ถูกบันทึกและทำ FTS index โดยไม่ผ่าน guard; file path ก็ไม่ได้ตรวจรูปแบบ secret การทดสอบด้วยค่าจำลองพบว่า secret-format tag ถูกเก็บได้ นี่เป็นข้อจำกัดของชั้นป้องกัน ไม่ใช่การยืนยันว่ามีการส่งข้อมูลออกจากเครื่อง |
| **กลาง** | path guard เป็น denylist ไม่ใช่ sandbox | [`validate_local_file_path`](src/kmem/security.py#L69) บล็อกตำแหน่งสำคัญที่ระบุไว้ แต่ `allowed_file_roots` ว่างได้โดยปริยาย จึงรับ path อื่นนอกเหนือจาก denylist ได้ ตัวโปรแกรมเก็บ path อ้างอิง ไม่ได้อ่านเนื้อหาไฟล์ให้อัตโนมัติ แต่ไม่ควรถือว่านี่เป็นขอบเขตแยกสิทธิ์ให้ agent; หากต้องการจำกัดจริงควรกำหนด `allowed_file_roots` |
| **กลาง** | optional dependency ขาดแล้ว error ไม่ชัดเจน | pyproject แยก `[vector]`/`[mcp]` ถูกต้องและ imports ถูกเรียกแบบ lazy; ทดลองรันด้วย Python ที่ปิด site-packages แล้ว `init`, `put`, `search --mode fts` ผ่าน แต่ `embed` ล้มด้วย `ModuleNotFoundError` ของ dependency และการสร้าง MCP server ล้มเมื่อไม่มี `mcp` โดย [`cli.main`](src/kmem/cli.py#L234) ไม่ได้แปลง `ModuleNotFoundError` เป็นข้อความแนะนำติดตั้ง extra ส่วน `kmem-mcp` ยังถูกประกาศเป็น script entry point แม้ไม่ได้ติดตั้ง extra |
| **กลาง** | model paths เริ่มต้นผูกกับเครื่องผู้พัฒนา | [`default_models`](src/kmem/config.py#L29) ตั้งค่า model directory เป็น `/d/tools/local_ai_models/...` ซึ่งไม่มีบนเครื่อง clone ทั่วไป และ weights ไม่ได้อยู่ใน package/repository การใช้ FTS ไม่ได้รับผลกระทบ แต่ผู้ใช้ต้องดาวน์โหลด weights และตั้งค่า path; `kmem init --model-dir` ตั้งได้เฉพาะ active model ปัจจุบัน |
| **ต่ำ** | hybrid search อ่าน vectors ทั้งชุดทุกครั้ง | [`search`](src/kmem/search.py#L120) โหลด vector rows ของ model/scope ทั้งหมดผ่าน [`get_vectors_for_model`](src/kmem/storage.py#L346) แล้วคำนวณ similarity ใน Python ตรง ๆ จึงมีต้นทุนเวลาและ RAM ที่เพิ่มตามจำนวน nodes; เหมาะกับชุดข้อมูลเล็ก แต่ควรทำ benchmark/จำกัด candidate เมื่อขนาดข้อมูลโต |
| **ต้องตรวจ ก่อนเผยแพร่** | พบ string รูปแบบ credential ใน test fixtures และ Git history | การสแกนแบบรูปแบบ (ไม่ตรวจว่า credential ใช้งานได้จริง) พบเฉพาะตัวอย่างที่ใช้ทดสอบ secret guard ใน [`test_config_and_security.py`](tests/test_config_and_security.py#L142) และพบในทั้ง 7 commits ที่ตรวจได้ ตัวอย่างดูเป็น test fixtures แต่การสแกนยืนยันความเป็น dummy/หมดอายุไม่ได้ **ห้ามเผยแพร่หากมีค่าใดเป็น credential จริง**; ตรวจยืนยันก่อน push, เปลี่ยน fixture ให้ชัดว่าเป็นค่า fake และถ้าเคยเป็น credential จริงให้ revoke พร้อมจัดการ Git history ด้วย รายงานนี้ไม่คัดลอกค่าเหล่านั้น |

## Dependencies และการติดตั้งจาก GitHub

- `pyproject.toml` ระบุ Python `>=3.11`, ไม่มี third-party runtime dependency สำหรับ core และแยก `vector`, `mcp`, `dev` extras; README มีคำสั่งติดตั้ง core และ full extras ชัดเจน
- ทดสอบ core ในสภาพแวดล้อมที่ไม่มี site-packages: `init`, บันทึกข้อมูล และ FTS search ใช้งานได้ในเครื่องตรวจนี้
- เงื่อนไขระบบที่ยังจำเป็นคือ SQLite ต้องรองรับ FTS5; README ระบุข้อกำหนดนี้แล้ว แต่ถ้า SQLite ไม่มี FTS5 การสร้างตารางจะล้มด้วย SQLite error และไม่มี fallback/diagnostic check เฉพาะ
- ผู้ใช้ที่ไม่มี ONNX/MCP ใช้ได้เฉพาะ core; การเรียก feature ที่ต้องใช้ extras ยังไม่มี error message ที่บอกคำสั่งติดตั้งที่ควรใช้
- ทดสอบ `uv build --offline`: สร้าง sdist และ wheel สำเร็จ
- ใน checkout นี้ไม่มี Git remote และไม่มี `.github/workflows/`; จึงยังไม่มีเป้าหมาย remote สำหรับ push และไม่มี CI ที่จะรันทดสอบให้อัตโนมัติเมื่อเปิด PR
- `uv.lock` อยู่ในสถานะ untracked และจะไม่ติดไปกับ PR เว้นแต่ผู้ดูแลเลือกเพิ่มเอง สำหรับ library ไม่จำเป็นต้อง commit lockfile เสมอไป แต่ควรตัดสินใจให้ชัด

## ผลการตรวจสอบ

- `pytest -q`: **19 passed**
- `uv build --offline`: **สำเร็จ** ทั้ง source distribution และ wheel
- core-only smoke test โดยไม่มี site-packages: **ผ่าน** สำหรับ init/put/FTS search; optional features ล้มตามข้อจำกัดข้างต้น
- SQLite FTS5 ใน environment ที่ตรวจ: **ใช้งานได้**
- ตรวจ Git status หลัง audit: `AUDIT_REPORT.md` เป็นไฟล์ใหม่ที่สร้างจากงานนี้; `uv.lock` เป็น untracked ที่พบก่อนเริ่มงานและไม่ได้แก้ไข; ไม่มีไฟล์ source ที่แก้ไขจากการตรวจ

## ข้อเสนอแนะก่อน merge/เผยแพร่

1. แก้การตั้ง permission ให้แตะเฉพาะ directory ที่ kmem เป็นเจ้าของ/สร้างเอง ห้าม chmod parent path ที่ผู้ใช้ระบุโดยตรง
2. Serialize fields แบบมีขอบเขตชัดเจนก่อน hash และเพิ่ม regression test สำหรับ summary/content ที่มี newline
3. ขยาย secret guard ให้ครอบคลุม tags และ path หรือเขียนขอบเขตของการตรวจให้ชัด พร้อมตั้ง `allowed_file_roots` หากต้องการจำกัดการอ้างอิงไฟล์
4. เพิ่ม error handling สำหรับ `numpy`/ONNX, MCP และ SQLite ที่ไม่มี FTS5 โดยบอก extra/ข้อกำหนดที่ต้องติดตั้ง ไม่ auto-install และไม่ fallback เงียบ
5. ย้าย default model paths ออกจาก absolute path ของเครื่องผู้พัฒนา และเพิ่ม CI ที่ทดสอบ core-only, extras และ build
6. ตรวจ test fixtures ที่มีรูปแบบคล้าย credential ก่อน push; หากยืนยันว่าเป็น fake ให้ทำให้ชัดเจนและรักษาไว้เฉพาะเมื่อไม่ก่อ false positive ใน secret scanning

**ข้อสรุป:** ส่ง PR เพื่อ review ได้ในเชิง packaging/build แต่ควรแก้หรือบันทึกการยอมรับ finding ระดับสูงก่อน merge และไม่ควรโฆษณาว่า security-complete จนกว่าจะจัดการประเด็น permission, secret coverage และ fixture/history review

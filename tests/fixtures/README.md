# vast.ai CLI fixtures

The fake `vastai` (`tests/fakes/vastai`) answers from these files, and the contract tests
(`pytest -m contract`) parse them with the schemas in `src/vastgpu/schemas/vast.py`. No real
vast.ai call has been recorded yet, so every file is **synthetic**: hand-written in the shapes of
`vastai` 1.10.0 with `--raw` and the docs.vast.ai pages cited in the README's "vast.ai facts"
table. Most carry a `_synthetic` key saying so; the error objects, empty lists and the HTML error
text cannot, so this table is the label for all of them.

After the owner's first real rental, `make test-live` checks real `search offers` output against
the same schemas. Replace a fixture with a real, redacted answer only from a call the owner ran,
and change its provenance to `recorded <date>`.

`tests/test_policy.py` fails if a file in this folder is missing from this table.

| Fixture | vastai call | Shape source | Provenance |
| --- | --- | --- | --- |
| `recorded_ssh_host_key_changed.txt` | `ssh` (not vastai): its stderr when a pinned host key changed | OpenSSH's own message | recorded 2026-11-04: vastgpu 0.12.1 writing the pair key to E's runner VM 59091621 a minute after it first answered; the start was cut by vastgpu's 600-character tail, and the owner's home is redacted to `~` |
| `synthetic_offers_dph_total.json` | `search offers --raw` | `cli/display.py:58-84`; API search-offers example (`dph_total`, `cuda_max_good`) | synthetic |
| `synthetic_offers_vm.json` | `search offers --raw` with `vms_enabled=true` | `vms_enabled` in `cli/commands/offers.py:123` ("is the machine a VM instance"); one offer true, one false | synthetic |
| `synthetic_offers_dph.json` | `search offers --raw` | CLI search-offers field table (`dph`, `cuda_vers`) | synthetic |
| `synthetic_offers_empty.json` | `search offers --raw`, no match | an empty JSON list | synthetic |
| `synthetic_offers_wrapped.json` | `search offers --raw` | an `{"offers": [...]}` object, refused | synthetic |
| `synthetic_offers_missing_id.json` | `search offers --raw` | an offer without `id`, refused | synthetic |
| `synthetic_offers_missing_price.json` | `search offers --raw` | an offer without a price, refused | synthetic |
| `synthetic_offers_wrong_type.json` | `search offers --raw` | strings where numbers belong, refused | synthetic |
| `synthetic_offers_not_json.txt` | `search offers --raw` | an HTML error page on stdout, refused | synthetic |
| `synthetic_create.json` | `create instance --raw` | create-instance "Return value" (`success`, `new_contract`) | synthetic |
| `synthetic_create_runner.json` | `create instance --raw` | the same, for a paired stage's second create | synthetic |
| `synthetic_create_no_contract.json` | `create instance --raw` | the same without `new_contract`, refused | synthetic |
| `synthetic_instance_loading.json` | `show instance --raw` | API show-instance (`actual_status` loading, `dph_total`) | synthetic |
| `synthetic_instance_running.json` | `show instance --raw` | the same, running | synthetic |
| `synthetic_instance_runner_running.json` | `show instance --raw` | the same shape for a paired stage's second instance (a VM runner) | synthetic |
| `synthetic_instance_running_doc_names.json` | `show instance --raw` | the CLI doc names (`status`, `dph`) | synthetic |
| `synthetic_instance_provisioning_doc_names.json` | `show instance --raw` | null status while provisioning | synthetic |
| `synthetic_instance_exited.json` | `show instance --raw` | `exited`, which never reaches running | synthetic |
| `synthetic_instance_expensive.json` | `show instance --raw` | a real price above `--max-dph` | synthetic |
| `synthetic_instance_no_price.json` | `show instance --raw` | no price, refused | synthetic |
| `synthetic_instance_gone.json` | `show instance --raw` after destroy | `{"instances": null}`, read as gone | synthetic |
| `synthetic_show_instances.json` | `show instances --raw` | a flat JSON list (`instances.py:1060-1063`) | synthetic |
| `synthetic_invoices.json` | `show invoices --only_charges --raw` | the shape of a real answer seen in a read-only call on 2026-11-03 (strings for numbers; per-instance GPU, storage, download and upload lines per UTC day), with made-up amounts, plus another instance's line and a payment | synthetic |
| `synthetic_invoices_empty.json` | `show invoices --only_charges --raw` | an empty JSON list: nothing billed yet | synthetic |
| `synthetic_error_401.json` | any call, bad key | `cli/main.py:54-64`: `{"error": true, ...}` on stderr, exit 0 | synthetic |
| `synthetic_error_offer_gone.json` | `create instance` on an offer that is gone | an HTTP 400 error object in the shape of `cli/main.py:54-64`; the message is invented (vast.ai's wording for a gone offer is not documented) | synthetic |
| `synthetic_offers_three.json` | `search offers --raw` | three offers: the cheapest too small (40 GB), then two that fit | synthetic |
| `synthetic_instance_wrong_gpu.json` | `show instance --raw` | a running instance on another GPU than the stage's | synthetic |
| `synthetic_instance_no_gpu_info.json` | `show instance --raw` | a running instance without `gpu_name` and `num_gpus` | synthetic |
| `synthetic_error_404.json` | any call, unknown instance | the same, 404 | synthetic |

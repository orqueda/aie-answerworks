# Tutorials

Step-by-step walk-throughs you can run with a terminal. They use the keyless fake provider unless a tutorial says otherwise (the hybrid search one uses a local model through Ollama), and none of them edits tracked files.

| Tutorial | You will |
|---|---|
| [Run the whole system](whole-system.md) | Sign in, change a password and use the admin API, with or without provider keys |
| [Saved conversations (API)](conversations-api.md) | Chat, stream, switch models and see that conversations are private |
| [The web app](web-app.md) | Use Chat, Conversations, Ask and the admin pages |
| [Your documents (RAG)](documents-rag.md) | Upload, index two ways, compare retrieval, share a corpus and refresh it on a schedule |
| [Hybrid search](hybrid-search.md) | Index a sample document set, search it by meaning, by keywords and both, compare the modes with a local model and try Milvus for BM25 |
| [Observability](observability.md) | Follow a request by id, read metrics and traces, give someone monitor access, open the dashboards |

The Quickstart and the Docker Compose steps are in the [README](https://github.com/orqueda/aie-answerworks#quickstart) and [deployment](../deployment.md).

## Credentials used in the tutorials

The tutorials below read the accounts from shell variables instead of fixed values. Set them once in each terminal you use (choose your own values; passwords are 12 to 128 characters):

```bash
export ADMIN_EMAIL=<admin email>
export ADMIN_PASSWORD=<admin password>
export USER1_EMAIL=<first user`s email>
export USER1_TEMP_PASSWORD=<temporary password the admin gives the user>
export USER1_PASSWORD=<password the user chooses at first sign-in>
```

`USER1_PASSWORD` only works after the user has replaced the temporary one (see "See the forced password change" below). Quote a value that contains spaces or shell characters, for example `export ADMIN_PASSWORD='a long passphrase'`.

## Adding users (admin)

There is no sign-up page: an admin creates each account with a temporary password, and the user must replace it at first sign-in. With the API running and the first admin created (`make create-admin`):

```bash
# 1. Sign in as the admin and keep the access token
TOKEN=$(curl -s localhost:8000/auth/login -H 'Content-Type: application/json' \
  -d "{\"email\":\"$ADMIN_EMAIL\",\"password\":\"$ADMIN_PASSWORD\"}" | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')

# 2. Create the user (temporary password: 12 to 128 characters; "role" is optional, "user" by default)
curl -s localhost:8000/admin/users -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d "{\"email\":\"$USER1_EMAIL\",\"temporary_password\":\"$USER1_TEMP_PASSWORD\"}"

# 3. List users and their ids
curl -s localhost:8000/admin/users -H "Authorization: Bearer $TOKEN"

# 4. Deactivate a user (here, id 2)
curl -s -X PATCH localhost:8000/admin/users/2 \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"is_active": false}'

# or using the email
ID=$(curl -s localhost:8000/admin/users -H "Authorization: Bearer $TOKEN" \
  | jq -r --arg email "$USER1_EMAIL" '.[] | select(.email==$email) | .id')
curl -s -X PATCH localhost:8000/admin/users/$ID \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"is_active": false}'
```

Give the temporary password to the user over a secure channel. The same calls work from the interactive docs at http://localhost:8000/docs (sign in with `POST /auth/login`, click **Authorize**). More in the [admin guide](../admin-guide.md).

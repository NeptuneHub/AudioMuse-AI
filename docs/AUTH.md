# Authentication

Everything is set in **Administration > Setup Wizard > Authentication**. On a new install the wizard opens by itself.

## No login

Set **Enable authentication** to `False` and click **Save**. Anyone who can reach AudioMuse-AI can use it, so do this only on a trusted network.

## Login with username and password

1. Set **Enable authentication** to `True`.
2. Fill in **Admin Username**, **Admin Password** and **Confirm Admin Password**.
3. Leave **JWT Secret** blank: one is created and saved for you.
4. Click **Save**.

## Users and roles

Add, disable or delete users in **Administration > Users**.

- **Admin**: can do everything, including the whole **Administration** menu. Admins can install plugins and restore backups, so choose only people you trust with the server.
- **Normal user**: can use the music features only.

A disabled user is signed out at once and cannot log in. The last active admin cannot be disabled or deleted.

## API token for plugins and scripts

1. Set **API token** in the wizard and click **Save**.
2. Enter the same token in the plugin: Navidrome (v7 or later, see [NAVIDROME](NAVIDROME.md)) or Jellyfin (`v0.1.51` for Jellyfin 10.10.7, `v0.1.52` for Jellyfin 10.11).
3. Scripts send it as `Authorization: Bearer <token>`. All the API calls are listed at `/apidocs/`.

The token has admin rights, so keep it secret.

For example, this clears the **No voice songs** list, so the next analysis looks for their lyrics again. Put it in cron to repeat it:

```bash
curl -X POST "http://audiomuse.local:8000/api/analysis/no_voice/clear" \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"confirmation":"I want to clean the no voice list. This action is not reversible"}'
```

## Login with single sign-on (OIDC)

These steps are for **authentik** (tested with 2026.11.1), the only provider covered by support. First create a local admin as above: you need it if the provider is down.

**1. In AudioMuse-AI, copy the two URLs**

Open the wizard, set **Enable single sign-on** to `Enabled` and check **Redirect URL to register at the provider**. It must be the address your users open, for example `https://audiomuse.example.com/auth/oidc/callback`. Copy it, copy the **Back-channel logout URL** below it, and keep this page open.

**2. In authentik, create the application**

Go to **Applications > Applications > New Application** and use:

| Setting | Value |
|---|---|
| Name / Slug | `AudioMuse-AI` / `audiomuse` |
| Provider type | OAuth2/OpenID Connect |
| Client type | Confidential |
| Authorization flow | `default-provider-authorization-implicit-consent` |
| Invalidation flow | `default-provider-invalidation-flow` |
| Redirect URI | The copied Redirect URL, matching mode **Strict** |
| Logout URI / Logout method | The copied logout URL / Back-channel |
| Signing key | Any RSA or EC key |

Leave the other settings as they are.

**3. In authentik, create the two groups**

1. In **Directory > Groups** create `audiomuseai-admin` and `audiomuseai-users`, and add your users to one of them.
2. In the application, open **Policy / Group / User Bindings**, bind both groups and set **Policy engine mode** to `Any`.

Users outside both groups cannot sign in.

**4. In AudioMuse-AI, paste the settings**

| Wizard field | Value |
|---|---|
| Issuer URL | The **OpenID Configuration URL** from **Applications > Providers > your provider** |
| Client ID / Client secret | Copy them from the same provider |
| User group | `audiomuseai-users` |
| Admin group | `audiomuseai-admin` |

Click **Test provider connection**, then **Save**. Then try **Sign in with SSO** on the login page. The user is created at the first login.

Setting single sign-on back to `Disabled` deletes these settings and signs out the SSO users.

## Other providers and self-signed certificates

**Another provider**: the wizard has a hidden section, **Advanced provider settings**. Its **Scopes**, **Username claim** and **Groups claim** are there for providers different from authentik, which could need other values. With authentik leave them as they are.

**Self-signed certificate on the provider**: paste it in **Provider certificate (PEM)** and keep **Check the provider certificate** on. Use a hostname in the Issuer URL, not an IP. In authentik, first select that certificate in **System > Brands > Edit > Other global settings > Web Certificate**.

All the fields are described in [PARAMETERS](PARAMETERS.md).

## Remove a user's SSO access

1. At the provider, remove the user from both groups.
2. End their sessions there. In authentik: **Directory > Users > the user > Sessions**.

With the Back-channel logout URL registered, the user is signed out of AudioMuse-AI at once. Without it, an open session can last up to 8 hours.

Deleting the user in **Administration > Users** also signs them out at once, but they can come back while they are still in one of the groups.

## Problems and password reset

| Problem | What to do |
|---|---|
| **Test provider connection** fails | Check the Issuer URL, the certificate, and that the AudioMuse-AI server can reach the provider |
| The provider refuses the redirect URL | It must be identical in the wizard and at the provider: `http` or `https`, host, port and path |
| "The single sign-on redirect URL must be a full http:// or https:// URL" | The field is empty. Log in as local admin, open the wizard, check the Redirect URL and save |
| "Your single sign-on attempt expired" | Click the SSO button again and finish within 10 minutes. Check that cookies are enabled |
| "This username already belongs to another AudioMuse-AI account" | Delete the other account in **Administration > Users**, or choose another **Username claim** |
| Wrong role, or "You are not a member of an authorized AudioMuse-AI group" | Check the group names, the scopes and the groups claim, then sign in again |
| Connection timeout to a slow provider | Raise the environment variables `OIDC_HTTP_CONNECT_TIMEOUT` or `OIDC_HTTP_READ_TIMEOUT` |
| After a login on `https://`, the `http://` address stays on the login page | Use one address only, or log out on `https://` first |
| authentik does not sign the user out of AudioMuse-AI | authentik refuses a self-signed certificate on AudioMuse-AI: use a trusted one, or a local `http://` address as Logout URI |

For more details, look for `Single sign-on` in the Flask logs.

### Password reset

If you lost access to every admin account, run this with your own database values. It deletes **all** the admins, including the SSO ones:

```bash
PGPASSWORD=audiomusepassword psql -h 192.168.3.213 -p 5432 -U audiomuse -d audiomusedb \
  -c "DELETE FROM app_config WHERE key IN ('AUDIOMUSE_USER','AUDIOMUSE_PASSWORD'); DELETE FROM audiomuse_users WHERE role = 'admin';"
```

Then open AudioMuse-AI: the Setup Wizard asks for a new admin. If `psql` is missing, install it with `sudo apt install -y postgresql-client`.

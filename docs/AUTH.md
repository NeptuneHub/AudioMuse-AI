# Authentication

Everything is set in **Administration > Setup Wizard > Authentication**. On a new install the wizard opens by itself.

## No login

Set **Enable authentication** to `False` and click **Save**. Anyone who can reach AudioMuse-AI can use it, so do this only on a trusted network.

## Login with username and password

1. Set **Enable authentication** to `True`.
2. Fill in **Admin Username**, **Admin Password** and **Confirm Admin Password**. They are asked only at the first setup; later, add and manage users in **Administration > Users**.
3. **API token** (optional): needed only for server-to-server integrations, such as the Navidrome plugin (v7 or later, see [NAVIDROME](NAVIDROME.md)) and the Jellyfin plugin (`v0.1.51` for Jellyfin 10.10.7, `v0.1.52` for Jellyfin 10.11). Enter the same token in the plugin. Scripts send it as `Authorization: Bearer <token>`.
4. **JWT Secret** (optional): set it so users stay signed in after a restart.
5. Click **Save**.

## Admin and normal users

There are two roles:
- **Admin**: can do everything, including the configuration and the recurring tasks: **Analysis and Clustering** and the whole **Administration** menu (Setup Wizard, Users, Scheduled Tasks, Cleaning, Backup and Restore, Provider Migration, Manage Plugins).
- **Normal user**: uses the music features (playlists, searches, song path and so on) but has no access to the configuration or the recurring tasks.

Create users and pick their **Role** in **Administration > Users**. With single sign-on, members of the **Admin group** sign in as admin and everybody else as a normal user.

## Calling the API from scripts and cron

The **API token** works as an admin credential on every endpoint. Send it on each request as `Authorization: Bearer <token>`; when authentication is disabled no header is needed. The token is admin-equivalent, so keep it out of command lines and world-readable files: a `curl` config file readable only by the cron user does that.

Create `~/.config/audiomuse.curlrc` with `chmod 600`:

```ini
header = "Authorization: Bearer <token>"
```

The interactive API reference is at `/apidocs/`. For example, this clears the **No voice songs** list, the same action as the button on the dashboard card:

```bash
curl -fsS --config ~/.config/audiomuse.curlrc \
  -X POST "http://audiomuse.local:8000/api/analysis/no_voice/clear" \
  -H "Content-Type: application/json" \
  -d '{"confirmation":"I want to clean the no voice list. This action is not reversible"}'
```

The confirmation phrase is the exact text the page asks for; a missing or different phrase answers `400`. On success the response is `{"success": true, "deleted": 123}`. The songs stay in the library and the next analysis (the scheduled **Analysis** task or a manual run) looks for their lyrics again. To start that analysis immediately from the same job as well, call:

```bash
curl -fsS --config ~/.config/audiomuse.curlrc \
  -X POST "http://audiomuse.local:8000/api/analysis/start" \
  -H "Content-Type: application/json" \
  -d '{"num_recent_albums": 0}'
```

`num_recent_albums: 0` scans every album; without a body the call uses the configured `NUM_RECENT_ALBUMS` and `TOP_N_MOODS`. If another analysis or clustering is already running the call answers `409`; in that case skip it, because the next analysis picks the cleared songs up anyway.

A crontab line that clears the list on the first day of every month at 04:00:

```cron
0 4 1 * * curl -fsS --config /home/audiomuse/.config/audiomuse.curlrc -X POST "http://audiomuse.local:8000/api/analysis/no_voice/clear" -H "Content-Type: application/json" -d '{"confirmation":"I want to clean the no voice list. This action is not reversible"}' >/dev/null 2>&1
```

Use the URL, and any reverse-proxy path prefix, you normally open AudioMuse-AI with. The same endpoint works from a systemd timer, Windows Task Scheduler, or your NAS scheduler.

## Login with single sign-on (OIDC)

Single sign-on (SSO) lets you use your existing identity provider, such as authentik, to sign in to AudioMuse-AI. Both the SSO button and the local username and password form are available on the login page.

On the first setup, enable authentication and create a local admin account. Keep its credentials handy so you can manage users and sign in if your identity provider is unavailable.

### Quick setup with authentik

This setup was tested with authentik 2026.11.1. In this example, authentik is at `https://authentik.example.com` and AudioMuse-AI is at `https://audiomuse.example.com`. Substitute your own addresses.

**1. Copy your redirect URL from AudioMuse-AI**

Open **Administration > Setup Wizard > Authentication** using the address you normally use to access AudioMuse-AI. Enable authentication and single sign-on. Click **Copy URL** next to **Redirect URL to register at the provider**.

For example:

```text
https://audiomuse.example.com/auth/oidc/callback
```

**2. Create the application in authentik**

In the authentik admin interface, open **Applications > Applications > New Application** to create the application and its provider together. Use these settings.

| Setting | Value |
|---|---|
| Name | `AudioMuse-AI` |
| Slug | `audiomuse` |
| Provider type | OAuth2/OpenID Connect |
| Client type | Confidential |
| Authorization flow | `default-provider-authorization-implicit-consent` (or the explicit-consent flow) |
| Invalidation flow | `default-provider-invalidation-flow` |
| Redirect URI | Paste the copied URL with the **Strict** matching mode |
| Logout URI | Leave empty. AudioMuse-AI handles its own session logout |
| Signing key | Select an available RSA or EC signing key (recommended) |
| Scopes | Keep the default `openid`, `profile` and `email` mappings |
| Issuer mode | Use the application-specific issuer |

Create the application. Open its provider and copy the generated **Client ID** and **Client Secret**. See the [authentik provider setup guide](https://docs.goauthentik.io/add-secure-apps/providers/oauth2/create-oauth2-provider/).

**3. Restrict application access with two groups (recommended)**

In authentik, create these groups under **Directory > Groups** and assign your users to the appropriate group.

| Group | Access |
|---|---|
| `audiomuse-admins` | Administrator |
| `audiomuse-users` | Normal user |

Open the AudioMuse-AI application in authentik. Under **Policy / Group / User Bindings**, bind both groups to the application and set its **Policy engine mode** to `Any`.

With these two bindings, membership in either group grants SSO access. Members of neither group are denied access. Without application bindings, authentik allows all its users to access the application. See [authentik application access bindings](https://docs.goauthentik.io/add-secure-apps/applications/manage_apps/#use-bindings-to-control-access).

**4. Paste the settings in AudioMuse-AI**

In the authentik admin interface, go to **Applications > Providers**, click the AudioMuse-AI provider and open its **Overview** tab. Copy the **OpenID Configuration URL**, for example `https://authentik.example.com/application/o/audiomuse/.well-known/openid-configuration`. Paste the entire URL into **Issuer URL** in AudioMuse-AI.

| Wizard field | Value |
|---|---|
| Issuer URL | `https://authentik.example.com/application/o/audiomuse/` or paste authentik's full OpenID Configuration URL |
| Client ID | Copy from authentik |
| Client secret | Copy from authentik |
| Admin group | `audiomuse-admins` |

All the advanced settings are already filled with suitable defaults. Click **Test provider connection**, then **Save**. The test reads the provider configuration and fills in the exact issuer URL. Open the login page and try **Sign in with SSO** to verify the client credentials, redirect URL and user claims.

Authentik controls who can sign in through the application bindings. You can authorize any groups in authentik. All authorized users receive normal access to AudioMuse-AI by default. Only members of the group specified in **Admin group** receive admin access. Leave that field empty to give all SSO users normal access.

### Use a different OpenID Connect provider

Create a web application (authorization code flow with PKCE S256) and register the exact redirect URL shown by AudioMuse-AI. Choose a confidential client using `client_secret_basic` or `client_secret_post`, or a public client if supported. Copy the issuer, client ID and, for confidential clients, the client secret into the wizard. When switching an existing client to public, clear the client secret and save.

AudioMuse-AI uses standard OIDC discovery, signed ID tokens and JSON UserInfo. It supports both asymmetric signing keys and shared-secret HMAC signing. It automatically reads the authorization, token, UserInfo and signing-key endpoints from discovery.

The provider must send a username claim and, if you want SSO admins, a group membership claim. Configure the provider to release those claims and adjust the advanced settings if necessary. For example, with Authelia add `groups` to the default scopes. With Keycloak, configure the group membership mapper if you want group-based admin access. Use the actual claim names and group values returned by your provider.

### Advanced provider settings

For most authentik installations you can leave this section collapsed.

| Field | Default | When to change it |
|---|---|---|
| Scopes | `openid profile email` | Add a provider-specific scope, such as `groups` for Authelia |
| Username claim | `preferred_username` | The provider supplies the username under a different claim |
| Groups claim | `groups` | The provider supplies group membership under a different claim |
| Button label | `Sign in with SSO` | Customize the text on the login page |
| Redirect URL override | Empty | The automatic URL is wrong, for example behind a reverse proxy |
| Provider certificate (PEM) | Empty | The HTTPS provider uses a private or self-signed certificate |
| Check the provider certificate | Verify | Keep verification enabled |

Use the automatic redirect URL unless you need to override it. The URL must match the provider's registration exactly, including the scheme, port and path. Use HTTPS for both the provider and AudioMuse-AI.

### Self-signed HTTPS certificate

If authentik uses its own certificate (for example on port 9443), configure it as the web certificate in **System > Brands > Edit > Other global settings > Web Certificate**. Under **System > Certificates**, download the certificate and paste the PEM text into **Advanced provider settings > Provider certificate (PEM)**. Keep **Check the provider certificate** enabled.

Use a hostname in the issuer URL, such as `https://auth.home:9443/application/o/audiomuse/`. A bare IP may cause authentik to serve a different certificate. Paste only a certificate from a trusted source. The configured certificate is used as the trust anchor for the provider's endpoints, including endpoints reached via an IP address with a different certificate hostname. Prefer the actual provider certificate when using an internal CA shared with other services.

Skipping certificate verification allows someone on the network path to impersonate the provider, including issuing admin identities. Plain HTTP also exposes credentials and tokens in transit.

### How SSO accounts and permissions work

- The first successful SSO login creates the user account. AudioMuse-AI identifies returning users by their provider issuer and subject, even if their provider username changes. If the proposed username is already used by another account, the login is refused.
- Members of the configured **Admin group** become admins. All other permitted users become normal users. Membership is checked at every SSO login, and the updated role applies to the user's existing sessions too.
- SSO accounts have no AudioMuse-AI password. Use the local admin to create or delete users and to change local passwords.
- Signing out of AudioMuse-AI ends its own session. To end your SSO session as well, sign out at the identity provider.
- To remove a user's access, revoke it at the provider and delete their AudioMuse-AI account under **Administration > Users** to revoke their existing sessions immediately. Otherwise the session can last up to 8 hours. A user still allowed by the provider can create their account again by signing in.

### Troubleshooting

| Problem | Check |
|---|---|
| Provider test fails | Issuer URL, reachability from the AudioMuse-AI server, and the provider certificate |
| Provider rejects the redirect URL | Copy the exact URL displayed in the wizard and register it with strict matching |
| Provider found, but sign-in fails | Client ID, client secret, authorization code flow, PKCE and signing settings |
| User signs in with the wrong role | Admin group spelling, scopes and groups claim. Sign in again after changing group membership |
| Username is missing or already in use | Username claim and existing local or SSO accounts |

Look for lines starting with `Single sign-on` in the Flask logs. You can always use your local admin credentials to return to the wizard and correct the settings.

## Password reset

If you have lost access to all admin accounts, reset admin access by deleting both the legacy admin config entries and all admin rows in `audiomuse_users`. This removes every admin account, whether single sign-on (OIDC) is enabled or not, and sends you back to the Setup Wizard on the next access to create a new admin user and password.

From an ubuntu cli you can install the postgresql client if you don't already have it:
```
sudo apt update && sudo apt install -y postgresql-client
```

Then replace these parameters:
- `PGPASSWORD=audiomusepassword`: database password
- `-U audiomuse`: database user
- `-d audiomusedb`: database name
- `-h 192.168.3.213`: database host
- `-p 5432`: database port

Run:
```
PGPASSWORD=audiomusepassword psql -h 192.168.3.213 -p 5432 -U audiomuse -d audiomusedb \
  -c "DELETE FROM app_config WHERE key IN ('AUDIOMUSE_USER','AUDIOMUSE_PASSWORD'); DELETE FROM audiomuse_users WHERE role = 'admin';"
```
If everything is configured correctly you should see something like:
```
DELETE 2
DELETE 1
```

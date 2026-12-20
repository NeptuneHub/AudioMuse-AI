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

## Login with single sign-on (OIDC)

Single sign-on adds a button to the login page; the username and password login keeps working. **Enable authentication** must be `True`.

The Setup Wizard always requires one local admin username and password, even when single sign-on is enabled. Single sign-on accounts are created on their first SSO login, so they cannot be used to complete the first setup. You can enable single sign-on in the same wizard; keep the local admin as a fallback for when the provider is unavailable.

SSO accounts have no AudioMuse-AI password. The Users page shows them as `admin (SSO)` or `user (SSO)` and offers no password change. An SSO admin cannot create or delete users or change passwords, because those actions must be confirmed with your own password: use the local admin for user management.

Role changes at the provider (moving a user into or out of **Admin group**) apply at the user's next SSO login. An open session keeps its old role until it expires (up to 8 hours); delete the account in **Administration > Users** to end its sessions immediately. Deleting an SSO account does not block the user for long: if the provider still allows them, their next SSO login creates the account again.

The [Password reset](#password-reset) command also removes SSO admin accounts. A user still in the provider's **Admin group** gets an admin account again at their next SSO login; to remove SSO admin access, remove the user from that group at the provider.

### Settings

| Field | What to enter |
|---|---|
| Enable single sign-on | `True` |
| Issuer URL | The issuer of your provider |
| Client ID | From the provider |
| Client secret | From the provider; blank for a public client |
| Scopes | Default `openid profile email`; add `groups` for Authelia |
| Username claim | Default `preferred_username` |
| Groups claim | Default `groups` |
| Admin group | Provider group whose members become admin; blank = nobody |
| Button label | Text of the login button |
| Redirect URL override | Blank, unless a reverse proxy shows the wrong address below |
| Provider certificate (PEM) | Only for an `https://` provider with a self-signed or own-CA certificate: paste that certificate |
| Check the provider certificate | `True`. `False` accepts any certificate: last resort only |

Then:
1. Register **Redirect URL to register at the provider** at your provider, exactly as shown. Never use a wildcard or regex.
2. Click **Test provider** and wait for "Provider found".
3. Click **Save**.

### Step by step: authentik

Example: authentik at `https://authentik.example.com`, AudioMuse-AI at `https://audiomuse.example.com`.

1. **Directory > Groups > New Group**: create `audiomuse-admins` and `audiomuse-users`.
2. **Directory > Users**: open each user, **Groups** tab, **Add to existing group**, and add them to one of the two groups.
3. **Applications > Providers > New Provider > OAuth2/OpenID Provider**:
   - **Provider Name**: `AudioMuse-AI`
   - **Client Type**: `Confidential`; copy the **Client ID** and **Client Secret**
   - **Redirect URIs/Origins**: **Add entry**, keep `Strict`, enter `https://audiomuse.example.com/auth/oidc/callback` (the value shown in the AudioMuse-AI wizard)
   - leave everything else as it is and click **Create**
4. **Applications > Applications**, arrow next to **New Application > with Existing Provider...**:
   - **Name**: `AudioMuse-AI`
   - **Slug**: `audiomuse`
   - **Provider**: `AudioMuse-AI`
   - click **Create Application**
5. Open the application, **Policy / Group / User Bindings > Create or bind... > Bind a group**: bind `audiomuse-admins`, then `audiomuse-users`.
6. In the AudioMuse-AI wizard:
   - **Enable single sign-on**: `True`
   - **Issuer URL**: `https://authentik.example.com/application/o/audiomuse/`
   - **Client ID** and **Client secret**: from step 3
   - **Admin group**: `audiomuse-admins`
   - **Button label**: `Sign in with authentik`
   - click **Test provider**, then **Save**
7. Open the login page and click **Sign in with authentik**.

**authentik with its own self-signed certificate (port 9443):**
1. **System > Brands**, **Edit** the default brand, **Other global settings > Web Certificate**: `authentik Self-signed Certificate`, **Save Changes**.
2. **System > Certificates**, expand `authentik Self-signed Certificate`, **Download Certificate**, and paste the file into **Provider certificate (PEM)**.
3. Use a host name in the issuer URL, for example `https://auth.home:9443/application/o/audiomuse/`, not a bare IP: on a bare IP authentik answers with a temporary certificate.

If single sign-on fails, the reason is in the Flask log on lines starting with `Single sign-on`.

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

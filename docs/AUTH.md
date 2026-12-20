# Authentication

From v1.0.0, only PostgreSQL and `TZ` must still be configured via environment variables. All other configuration values are managed through the browser Setup Wizard and stored in the database. For compatibility with older installations, environment variables are imported into the database automatically on first startup. The Setup Wizard is the landing page on a clean installation and is also available later from the menu under Administration > Setup Wizard.

Authentication is enabled by default since v0.9.6 through the `AUTH_ENABLED` parameter. It uses the mandatory `AUDIOMUSE_USER` and `AUDIOMUSE_PASSWORD`, plus the optional `API_TOKEN` and `JWT_SECRET`.

The `API_TOKEN` is only needed by external plugins. Set `JWT_SECRET` if you want sessions to survive a container restart; without it a new secret is generated at every start and everybody has to log in again.

The web UI provides a `/login` page where the user posts the username/password and receives a JWT cookie on success.  Subsequent browser requests are authenticated via that cookie.

Machine-to-machine callers may skip the login page by sending the `API_TOKEN` in an `Authorization: Bearer ...` header. For example:

```bash
curl -v \
  -X POST 'http://192.168.3.233:8000/api/analysis/start' \
  -H 'Authorization: Bearer 123456' \
  -H 'Content-Type: application/json' \
  -d '{}'
```

## Session validation and revocation

Every request authenticated with the JWT cookie is also validated against the `audiomuse_users` table:

- The user in the token must still exist; deleting a user immediately terminates their active sessions.
- Changing a user's password immediately invalidates every session token issued before the change (the token's issue time is compared with the `password_changed_at` column). When you change your own password, the response sets a fresh cookie so your current session keeps working; other devices are logged out.
- The role stored in the database wins over the role claim inside the token, so a stale token can never keep more privileges than the account currently has.

## Confirming sensitive operations

Creating a user, changing any password (your own, or - as an admin - another user's), and deleting a user require the acting user to re-enter their own password. The Users page asks for it in a dedicated confirmation field; API callers send it as `current_password` in the JSON body of `POST /api/users`, `PUT /api/users/<id>/password` and `DELETE /api/users/<id>`.

Bearer-token (`API_TOKEN`) callers are exempt from `current_password`: the token itself is the credential and it is not tied to an account password.

## Usernames

A new username, whether it is created on the Users page, by the Setup Wizard or by a first single sign-on login, is refused when:

- it is longer than 128 characters;
- it contains an invisible or control character, such as a line break, a tab, a zero-width space or a right-to-left override, because such a name can be made to look like another one;
- it differs from an existing account only by capital letters or by full-width letters, for example `Admin` or `ADMIN` next to `admin`.

Accented and non-Latin letters are allowed. Existing accounts are not changed by these rules and keep signing in. Letters of different alphabets that only look alike, such as the Cyrillic letter a in place of the Latin `a`, are not compared, so check new names on the Users page if you let people choose their own username at your provider.

A failed password login gives the same answer, after the same amount of work, whether the username does not exist, belongs to a single sign-on account, or has a different password, so the login page cannot be used to find out which usernames exist.

# Single sign-on (OIDC)

AudioMuse-AI can also sign users in through an external OpenID Connect provider such as authentik, Authelia or Keycloak. The feature is off by default. You turn it on in the Setup Wizard, in the Authentication section, and it only works when `AUTH_ENABLED` is true.

The username and password form stays on the login page, next to the new single sign-on button. The local admin account created by the Setup Wizard keeps working, so you can still sign in when the provider is down or misconfigured. Keep at least one local admin account and its password safe.

## How it works

1. The user clicks the single sign-on button on `/login`. AudioMuse-AI reads the provider's settings from `<issuer URL>/.well-known/openid-configuration` and sends the browser to the provider's login page. This is the OpenID Connect authorization code flow with PKCE (S256), a `state` and a `nonce`. These values are kept in a signed cookie that lasts 10 minutes, so a login started in one browser can only finish in that browser.
2. The user signs in at the provider. The provider sends the browser back to `/auth/oidc/callback`.
3. AudioMuse-AI exchanges the received code at the provider's token endpoint, using the client secret. Then it checks the ID token:
   - the signature: RS, ES or PS algorithms with the provider's published keys (JWKS), or HS256 with the client secret;
   - the issuer, the audience, the expiry (2 minutes of clock tolerance are allowed) and the nonce.

   When the username or the groups are not inside the ID token, AudioMuse-AI asks the provider's userinfo endpoint for them.
4. The provider identity is mapped to an AudioMuse-AI account:
   - The username is the value of the username claim (`preferred_username` by default) at the first login.
   - The first login creates the account automatically. Deciding who may log in is the provider's job: allow only the right users or groups to use the AudioMuse-AI application there.
   - The account remembers the provider identity (issuer + subject). After that, only the same identity can use that username. A username that already belongs to a local password account, or to another provider identity, is refused, and so is one that differs from such a name only by capital letters (see [Usernames](#usernames)). Accounts are never merged.
   - One provider identity always signs in to its one account. If the username changes at the provider later, the AudioMuse-AI account keeps its first name, and the role still follows the admin group.
   - The role is `admin` when the user is a member of the configured admin group, and `user` otherwise. It is checked again at every single sign-on login, so removing someone from the admin group demotes them at their next login. Single sign-on never demotes the last admin: that login is refused instead, and you sign in with the local admin.
5. The user gets the normal AudioMuse-AI session cookie (8 hours), exactly like a password login.

What single sign-on accounts cannot do:
- They have no AudioMuse-AI password. The Users page shows them as `user (SSO)` or `admin (SSO)` and offers no "Change password" for them.
- Creating users, deleting users and changing passwords must be confirmed with your own password (see above). An admin who signed in with single sign-on cannot do that, so manage users with a local admin account.
- Logout ends the AudioMuse-AI session only. The provider session stays open, so the next click on the single sign-on button may sign you in without asking for the password again.
- Deleting a single sign-on account on the Users page ends its sessions. If the provider still allows that user, the next single sign-on login creates the account again.
- Removing someone at the provider, or taking them out of the admin group, only takes effect at their next single sign-on login. A session that is already open keeps working, with its role, until it expires (up to 8 hours). To cut someone off at once, remove their access at the provider and then delete their account on the Users page.
- Turning single sign-on off hides the button and closes its routes, but sessions already opened through it also keep working until they expire. Delete the accounts on the Users page to end them sooner.
- If you change the issuer URL (another provider, or another application at the same provider), the provider identities change. Existing single sign-on accounts then can no longer log in ("username already belongs to another account"). Delete them on the Users page and they are created again at the next login.
- Changing the issuer URL or the client ID also clears the saved client secret, unless you type the new one in the same save. The secret of one provider is never sent to another.

## Configure a generic OpenID Connect provider

At the provider, create an application (also called a client or relying party) for AudioMuse-AI:

- **Client type**: confidential, with a client secret. A public client also works: leave the client secret blank in AudioMuse-AI.
- **Grant type**: authorization code. AudioMuse-AI always sends PKCE with S256.
- **Redirect URI**: exactly the value shown in the Setup Wizard under "Redirect URL to register at the provider", for example `https://audiomuse.example.com/auth/oidc/callback`. Behind a reverse proxy on a sub-path it includes that path, for example `https://example.com/audiomuse/auth/oidc/callback`. Register this one exact URL. Never use a wildcard or a regular expression such as `.*`: with it, anyone who can open your AudioMuse-AI login page can sign in as any of your users, admins included, who opens a link they send.
- **Scopes**: `openid`, `profile` and `email`. Add the scope that carries the groups if your provider needs one and you want admins to come from a group.
- **ID token signing**: any asymmetric algorithm whose keys the provider publishes (RS256, ES256, ...), or HS256 signed with the client secret.
- **Claims**: the username claim must be in the ID token or in the userinfo answer. For admin mapping, the groups claim must list group names. Pick a username claim that users cannot change themselves: a claim they can edit, such as a display name, lets someone take another person's name before that person's first login.

Then in AudioMuse-AI open **Administration > Setup Wizard > Authentication**:

1. Set **Enable authentication** to `True` (and create the local admin if this is a new install).
2. Set **Enable single sign-on** to `True` and fill in the fields:

   | Field | Meaning | Default |
   |---|---|---|
   | Issuer URL | The provider's issuer, the URL before `/.well-known/openid-configuration` | |
   | Client ID | The client ID of the AudioMuse-AI application at the provider | |
   | Client secret | Its client secret; blank for a public client | |
   | Scopes | Space-separated scopes, `openid` is always added | `openid profile email` |
   | Username claim | The claim that becomes the AudioMuse-AI username | `preferred_username` |
   | Groups claim | The claim that lists the user's groups | `groups` |
   | Admin group | Members of this group sign in as admin; blank means single sign-on never gives admin | |
   | Button label | Text of the button on the login page | `Sign in with SSO` |
   | Redirect URL override | Leave blank unless a reverse proxy hides the real address | |
   | Provider certificate (PEM) | Only for an `https://` provider with a self-signed or private-CA certificate, see below | |
   | Check the provider certificate | Keep `True`; `False` is a last resort, see below | `True` |

3. Copy **Redirect URL to register at the provider** into the provider's redirect URI list.
4. Click **Test provider**. It reads the discovery document and reports whether the issuer matches.
5. Click **Save**. AudioMuse-AI restarts, and the login page shows the single sign-on button.

The redirect URL is built from the address your browser uses: the `Host` header, `X-Forwarded-Proto`, and with `ENABLE_PROXY_FIX` also `X-Forwarded-Host` and `X-Forwarded-Prefix`. If the wizard shows a wrong address (for example `http://` behind an HTTPS proxy, or an internal host name), set **Redirect URL override** to the public address and register that same value at the provider. Use HTTPS in front of AudioMuse-AI (see [HTTPS](#https)).

Notes for other providers:
- **Authelia** returns most claims from the userinfo endpoint; AudioMuse-AI reads them from there. To use an admin group, add `groups` to **Scopes**.
- **Keycloak** sends groups only with a "Group Membership" mapper on the client (claim name `groups`). With "Full group path" on, group names start with `/`, so either turn it off or write the admin group as `/audiomuse-admins`.

## Provider on an IP address or with a self-signed certificate

AudioMuse-AI itself talks to the provider (discovery, token, userinfo and signing keys), so the AudioMuse-AI server must be able to reach and trust the issuer URL:

- **`http://`**, for example `http://192.168.1.20:9000/application/o/audiomuse/`: works with no extra setting. An IP address works like a host name. Use plain `http://` only inside a network you trust: the client secret and the tokens cross it unencrypted.
- **`https://` with a public certificate**, for example from Let's Encrypt: works with no extra setting.
- **`https://` with a self-signed certificate, or one from your own CA**: paste that certificate into **Provider certificate (PEM)**, the whole text from `-----BEGIN CERTIFICATE-----` to `-----END CERTIFICATE-----`. AudioMuse-AI then trusts only this certificate for the provider, also when you reach the provider by an IP address or a name that the certificate does not list. With your own CA you can paste either the CA certificate or the provider's own certificate. Never paste a private key: the wizard refuses it.
- **Last resort**: set **Check the provider certificate** to `False`. AudioMuse-AI then accepts any certificate from the provider, so anyone who can intercept the traffic between AudioMuse-AI and the provider can pose as the provider and sign in to AudioMuse-AI as any user, admins included. The Flask log warns at every sign-in while it is off, and **Provider certificate (PEM)** is ignored.

To get the certificate, open the issuer URL in a browser, click the warning or padlock icon next to the address, show the certificate and export it in PEM (Base64) format. With OpenSSL: `openssl s_client -connect 192.168.1.20:9443 </dev/null | openssl x509`. Add `-servername` and the host name when you reach the provider by name.

Moving an existing setup from `http://` to `https://`, or from an IP address to a name, changes the issuer URL, so existing single sign-on accounts stop working until you delete them on the Users page (see [How it works](#how-it-works)).

**Test provider** uses the two fields as they are on screen, before you save. When the provider renews a self-signed certificate, paste the new one: until then single sign-on fails with "Single sign-on failed", and the password login keeps working. Your browser opens the provider's login page too, so it shows its own warning for a self-signed certificate; that warning is separate from these settings.

## Step by step: authentik with admin and normal users

This example assumes authentik at `https://authentik.example.com` and AudioMuse-AI at `https://audiomuse.example.com`. Members of the authentik group `audiomuse-admins` become AudioMuse-AI admins, and members of `audiomuse-users` become normal users. Nobody else can sign in.

The menu and button names below are those of authentik 2026.11. Older versions use **Create** where this guide says **New ...**.

**1. Create the two groups.** In the authentik admin interface open **Directory > Groups**, click **New Group**, enter the **Group Name** `audiomuse-admins` and click **Create Group**. Do the same for `audiomuse-users`.

**2. Put the users in the groups.** Open **Directory > Users**, open a user, go to the **Groups** tab and click **Add to existing group**. In the dialog click **+**, tick the group, click **Confirm** and then **Add Group**. Add the people who will manage AudioMuse-AI to `audiomuse-admins`, and everybody else who may use it to `audiomuse-users`. An admin does not also need to be in `audiomuse-users`.

**3. Create the provider.** Open **Applications > Providers**, click **New Provider** and pick **OAuth2/OpenID Provider**:
- **Provider Name**: `AudioMuse-AI`.
- **Authorization Flow**: `default-provider-authorization-implicit-consent` signs users in without a consent screen; the `explicit-consent` flow asks once.
- **Client Type**: `Confidential` (the default).
- **Client ID** and **Client Secret**: keep the generated values and copy both for later.
- **Redirect URIs/Origins**: click **Add entry**, keep `Strict` and `Authorization`, and enter `https://audiomuse.example.com/auth/oidc/callback`. Use the value the AudioMuse-AI wizard shows. Never switch it to `Regex` with `.*`, even though authentik suggests it to allow any redirect URI: it lets an outsider sign in as any authentik user, admins included, who opens a link they send.
- **Signing Key**: keep a certificate, for example the preselected `authentik Self-signed Certificate`, to get RS256 tokens. If you clear it, authentik signs the tokens with HS256 and the client secret; AudioMuse-AI accepts that too.
- **Advanced protocol settings > Scopes**: keep the default `openid`, `email` and `profile` mappings. The `profile` scope carries `preferred_username` and `groups`. Leave **Subject mode** at its default and do not change it later: a different subject makes existing AudioMuse-AI single sign-on accounts unusable.

Click **Create**. Instead of steps 3, 4 and 5 you can also click **Applications > Applications > New Application**: its wizard asks for the same values (application, then **OAuth2/OpenID Provider**, then the provider settings, then **Bind existing policy/group/user** for each group) and creates everything with **Create Application**.

**4. Create the application.** Open **Applications > Applications**, click the arrow next to **New Application** and pick **with Existing Provider...**:
- **Name**: `AudioMuse-AI`.
- **Slug**: `audiomuse`. authentik fills in `audio-muse-ai` from the name; change it, because the slug becomes part of the issuer URL.
- **Provider**: `AudioMuse-AI`, the provider from step 3.
- **Launch URL** (optional): `https://audiomuse.example.com/auth/oidc/start`, so the tile in the authentik user dashboard signs straight into AudioMuse-AI.

Click **Create Application**.

**5. Allow only the two groups.** Open the application and go to **Policy / Group / User Bindings**. Click **Create or bind...**, pick **Bind a group**, select `audiomuse-admins` in **Group** and click **Create**. Repeat for `audiomuse-users`. Older versions name the button **Bind existing policy/group/user** and then ask for **Group**. Once an application has bindings, only members of a bound group may use it. Without any binding, every authentik user could log in and get a normal AudioMuse-AI account.

**6. Find the issuer URL.** Open the provider from step 3. Its overview shows **OpenID Configuration Issuer**, here `https://authentik.example.com/application/o/audiomuse/`.

**7. Configure AudioMuse-AI.** In **Administration > Setup Wizard > Authentication**:

| Field | Value |
|---|---|
| Enable authentication | `True` |
| Enable single sign-on | `True` |
| Issuer URL | `https://authentik.example.com/application/o/audiomuse/` |
| Client ID | the client ID from step 3 |
| Client secret | the client secret from step 3 |
| Scopes | `openid profile email` |
| Username claim | `preferred_username` |
| Groups claim | `groups` |
| Admin group | `audiomuse-admins` |
| Button label | `Sign in with authentik` |
| Redirect URL override | blank |

Check that **Redirect URL to register at the provider** is the same URL you entered in step 3, click **Test provider**, wait for "Provider found", and click **Save**.

**8. Try it.** Open AudioMuse-AI in a private browser window and click **Sign in with authentik**.
- A member of `audiomuse-admins` lands on the dashboard with the **Administration** menu. The Users page lists them as `admin (SSO)`.
- A member of `audiomuse-users` lands on the dashboard without the Administration menu, listed as `user (SSO)`.
- Someone in neither group gets an authentik "permission denied" page and never reaches AudioMuse-AI.

**9. Change roles later.** Move the user between the two groups in authentik. The new role applies at their next single sign-on login: they sign out of AudioMuse-AI and sign in again.

**authentik on its own HTTPS port without a public certificate.** On port 9443 authentik answers with a temporary certificate that it creates again at every start, so a pasted copy would stop working at its next restart. Give it a stored certificate first: open **System > Brands**, click **Edit** on the default brand, expand **Other global settings**, set **Web Certificate** to `authentik Self-signed Certificate` and click **Save Changes** (it applies within 30 seconds). Then open **System > Certificates**, expand `authentik Self-signed Certificate`, click **Download Certificate** and paste the file's content into **Provider certificate (PEM)**. authentik serves that certificate only when it is reached by a host name: reached by a bare IP address, such as `https://192.168.1.20:9443`, it still answers with the temporary one, and the wizard reports that the certificate is not trusted. So use a host name in the issuer URL, for example `https://auth.home:9443/application/o/audiomuse/`. A local DNS entry, or `extra_hosts` in the AudioMuse-AI compose file, is enough, and the name does not need to appear in the certificate. The other options are a reverse proxy with its own certificate in front of authentik, or its plain `http://` port 9000 inside a trusted network.

## Troubleshooting

The login page shows a short message. The exact reason is in the Flask log, on lines starting with `Single sign-on`.

- **The provider shows a redirect URI error**: the redirect URL registered at the provider differs from the one AudioMuse-AI sends. Compare it with the wizard, including `http`/`https`, the port and any sub-path.
- **"The HTTPS certificate of the provider is not trusted"**, or `CERTIFICATE_VERIFY_FAILED` in the log: the provider uses a self-signed or private-CA certificate. Paste it in **Provider certificate (PEM)** (see [Provider on an IP address or with a self-signed certificate](#provider-on-an-ip-address-or-with-a-self-signed-certificate)), or paste the new one if the provider renewed it.
- **The discovery document names a different issuer**: the issuer URL must be the provider's own issuer. Only a trailing `/` may differ.
- **The provider sent no `preferred_username` claim**: request the `profile` scope, or set **Username claim** to a claim your provider sends (for example `email`).
- **No `groups` claim** (a warning in the log): the user was signed in as a normal user because AudioMuse-AI could not see their groups. Add the groups scope or mapper at the provider.
- **The ID token failed verification because of `iat` or `exp`**: the clocks of the two servers differ by more than 2 minutes.
- **"This username already belongs to another AudioMuse-AI account"**: a local account, or an account of another provider identity, already has that name, or the same name in other capital letters. Delete it on the Users page, or use another username claim.
- **"The provider did not send a usable username"**: the username claim is missing, longer than 128 characters, or contains invisible or control characters (see [Usernames](#usernames)). Fix the name at the provider or choose another username claim.

# Password reset

If you have lost access to all admin accounts, reset admin access by deleting both the legacy admin config entries and the admin rows in `audiomuse_users`.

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

Then restart the Flask and worker containers. On next access you'll be able to set a new admin user and password.

If another admin still has access, do not use this procedure; the other admin can delete and recreate the admin account from the web UI.

## HTTPS

To have a more secure Authentication running everything over HTTPS is needed to avoid that your password go in plain text. This part is something that relay from your infrastructure and not from AudioMuse-AI itself. For example if you're deploy everything on K3S thatr come with Traefik integrated, and you have certmanager with let's encrypt, you can add an IngressRoute like this:

```
apiVersion: traefik.io/v1alpha1
kind: IngressRoute
metadata:
  name: audiomuse-ingressroute
  namespace: playlist
spec:
  entryPoints:
    - websecure
  routes:
    - match: Host(`playlist.192.168.3.169.nip.io`)
      kind: Rule
      services:
        - name: audiomuse-ai-flask-service
          port: 8000
  tls:
    certResolver: letsencrypt-production
```

## Media server plugins

The media server plugins authenticate with the `API_TOKEN`, so make sure the plugin and AudioMuse-AI are set to the same value.

> The Navidrome plugin supports it from release v7. See [NAVIDROME](NAVIDROME.md) for the full setup.
>
> The Jellyfin plugin supports it from `v0.1.51` (for Jellyfin 10.10.7) and `v0.1.52` (for Jellyfin 10.11).

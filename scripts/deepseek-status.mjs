import {FirefoxWeb, observeLogin} from './deepseek-firefox.mjs';

// Borrow BiDi only while the adapter is stopped. Only the dedicated supervisor may explicitly restore a missing tab.
const browser = new FirefoxWeb();
// The supervisor can cancel a probe while it owns the only BiDi session.
process.once('SIGTERM', async () => { await browser.close(); process.exit(0); });
try {
    await browser.connect();
    if (process.argv.includes('--restore-tab')) await browser.restoreTab();
    const tab = await browser.tab(true);
    const {current} = await browser.run(tab, observeLogin, true);
    console.log(current ? 'present' : 'absent');
} catch (err) {
    const states = new Map([
        ['Firefox BiDi: session not created', 'busy'],
        ['Firefox identity mismatch', 'offline'],
        ['Firefox unavailable', 'offline'],
        ['Firefox disconnected', 'offline'],
        ['Firefox connection timeout', 'offline'],
        ['DEEPSEEK_WEB_ACCOUNT_RESTRICTED', 'restricted'],
        ['DEEPSEEK_FIREFOX_TAB_MISSING', 'missing'],
        ['DEEPSEEK_WEB_AUTH_EXPIRED', 'absent'],
    ]);
    console.log(states.get(err.message) ?? 'unknown');
} finally {
    await browser.close();
}

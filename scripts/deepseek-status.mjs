import {FirefoxWeb, observeLogin} from './deepseek-firefox.mjs';

// Borrow BiDi only while the adapter is stopped. Never navigate or send a request.
const browser = new FirefoxWeb();
try {
    await browser.connect();
    const tab = await browser.tab(true);
    const {current} = await browser.run(tab, observeLogin, true);
    console.log(current ? 'present' : 'absent');
} catch (err) {
    const states = new Map([
        ['DEEPSEEK_WEB_ACCOUNT_RESTRICTED', 'restricted'],
        ['DEEPSEEK_FIREFOX_TAB_MISSING', 'missing'],
        ['DEEPSEEK_WEB_AUTH_EXPIRED', 'absent'],
    ]);
    console.log(states.get(err.message) ?? 'unknown');
} finally {
    await browser.close();
}

/* global browser */
"use strict";

const host = "org.trainctl.mail";
const alarm = "trainctl-mail";
let busy = false;

async function native(request) {
  const response = await browser.runtime.sendNativeMessage(host, request);
  if (response.error) {
    throw new Error(response.error);
  }
  return response;
}

async function confirmDelivery(result) {
  for (const delay of [0, 1000, 2000]) {
    if (delay) {
      await new Promise(resolve => setTimeout(resolve, delay));
    }
    try {
      await native(result);
      return;
    } catch (error) {
      if (delay === 2000) {
        throw error;
      }
    }
  }
}

async function sendPending() {
  if (busy) {
    return;
  }
  busy = true;
  try {
    const config = await native({operation: "settings"});
    if (!config.enabled) {
      return;
    }
    const identities = await browser.identities.list();
    const identity = identities.find(
      item => item.email.toLowerCase() === config.sender.toLowerCase()
    );
    const {mail} = await native({
      operation: "check",
      identity: identity ? config.sender : null,
    });
    if (!mail || !identity) {
      return;
    }
    const result = {operation: "settle", identity: config.sender, id: mail.id, token: mail.token};
    let tab;
    try {
      tab = await browser.compose.beginNew(undefined, {
        identityId: identity.id,
        to: [mail.to],
        subject: mail.subject,
        isPlainText: true,
        plainTextBody: mail.body,
      });
      const sent = await browser.compose.sendMessage(tab.id, {mode: "sendNow"});
      result.sent = sent.mode === "sendNow";
      result.message_id = sent.headerMessageId;
    } catch (error) {
      console.warn("Trainctl mail: Thunderbird send failed", error.name);
      result.sent = false;
      if (tab) {
        await browser.tabs.remove(tab.id).catch(() => {});
      }
    }
    await confirmDelivery(result);
  } catch (error) {
    console.warn("Trainctl mail:", error.message);
  } finally {
    busy = false;
  }
}

browser.alarms.onAlarm.addListener(event => {
  if (event.name === alarm) {
    void sendPending();
  }
});
browser.alarms.create(alarm, {periodInMinutes: 1});
void sendPending();

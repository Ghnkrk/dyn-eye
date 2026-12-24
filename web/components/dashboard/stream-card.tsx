"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";
import { toast } from "sonner";

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { since } from "@/components/layout/attention";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { streamApi } from "@/lib/api";
import { queryClient } from "@/lib/queryClient";
import type { StreamStatus } from "@/lib/types";
import { cn } from "@/lib/utils";

const STATE_LABEL: Record<StreamStatus["state"], string> = {
  running: "Running",
  paused: "Paused while fine-tuning",
  stopped: "Stopped",
};

function Tile({ label, value, hint }: { label: string; value: number; hint: string }) {
  return (
    <div className="flex flex-col rounded-md border bg-muted/30 px-3 py-2" title={hint}>
      <span className="text-xl font-semibold tabular-nums">{value}</span>
      <span className="text-xs text-muted-foreground">{label}</span>
    </div>
  );
}

function lastBatchText(batch: NonNullable<StreamStatus["discovery"]["last_batch"]>) {
  const when = batch.finished_at ? ` ${since(batch.finished_at)}` : "";
  const images = `${batch.images} image${batch.images === 1 ? "" : "s"}`;
  switch (batch.status) {
    case "done":
      return `Last run: ${images}, ${batch.clusters} cluster${batch.clusters === 1 ? "" : "s"} found${when}`;
    case "failed":
      return `Last run failed${when}. Its ${images} went back to the queue.`;
    case "interrupted":
      return `Last run was interrupted. Its ${images} went back to the queue.`;
    default:
      return null;
  }
}

/** Continuous intake: start/stop, what the filter decided, and when discovery runs next. */
export function StreamCard() {
  const [confirmRelease, setConfirmRelease] = useState(false);
  const [confirmStartOver, setConfirmStartOver] = useState(false);
  const { data: stream, error } = useQuery({
    queryKey: ["stream"],
    queryFn: streamApi.status,
    refetchInterval: (q) => (q.state.data && q.state.data.state !== "stopped" ? 2000 : 10000),
  });

  const refresh = () => {
    queryClient.invalidateQueries({ queryKey: ["stream"] });
    queryClient.invalidateQueries({ queryKey: ["attention"] });
  };
  const toggle = useMutation({
    mutationFn: () => (stream?.state === "stopped" ? streamApi.start() : streamApi.stop()),
    onSuccess: (r) => toast.success(r.message),
    onError: (e: Error) => toast.error(e.message),
    onSettled: refresh,
  });
  const release = useMutation({
    mutationFn: streamApi.releaseClusters,
    onSuccess: (r) => toast.success(r.message),
    onError: (e: Error) => toast.error(e.message),
    onSettled: () => {
      setConfirmRelease(false);
      refresh();
    },
  });

  const startOver = useMutation({
    mutationFn: streamApi.startOver,
    onSuccess: (r) => toast.success(r.message),
    onError: (e: Error) => toast.error(e.message),
    onSettled: () => {
      setConfirmStartOver(false);
      refresh();
    },
  });

  const stopped = stream?.state === "stopped";
  const discovery = stream?.discovery;
  const held = discovery?.state === "held";
  const trouble = Boolean(stream?.error) || discovery?.state === "retrying";
  const fill = discovery && stream ? Math.min(100, (stream.queued / discovery.batch_size) * 100) : 0;
  const lastBatch = discovery?.last_batch ? lastBatchText(discovery.last_batch) : null;

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-start justify-between gap-3">
        <div className="flex max-w-2xl flex-col gap-1">
          <CardTitle>Image stream</CardTitle>
          <CardDescription>
            Images dropped into the inbox are filtered as they arrive. Discovery starts by itself once enough unknown
            ones are waiting.
          </CardDescription>
        </div>
        {stream && (
          <div className="flex items-center gap-2">
            <Badge variant={stopped ? "outline" : "secondary"}>
              {stream.state === "running" && (
                <span className="mr-1.5 inline-block h-2 w-2 animate-pulse rounded-full bg-lime-500" />
              )}
              {STATE_LABEL[stream.state]}
            </Badge>
            {stopped && stream.received > 0 && (
              <Button size="sm" variant="ghost" onClick={() => setConfirmStartOver(true)}>
                Start over
              </Button>
            )}
            <Button size="sm" variant={stopped ? "default" : "outline"} disabled={toggle.isPending} onClick={() => toggle.mutate()}>
              {toggle.isPending ? "Working..." : stopped ? "Start stream" : "Stop stream"}
            </Button>
          </div>
        )}
      </CardHeader>

      <CardContent className="flex flex-col gap-4">
        {!stream && (error ? <p className="text-sm text-destructive">{error.message}</p> : <Skeleton className="h-24 w-full" />)}
        {stream && discovery && (
          <>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <Tile label="Received" value={stream.received} hint="All images the stream has handled so far" />
              <Tile label="Known" value={stream.known} hint="The model recognised a defect; kept as replay data for fine-tuning" />
              <Tile label="Unknown" value={stream.unknown} hint="Nothing recognised; sent on to discovery" />
              <Tile
                label={stream.rejected ? "Duplicates / unreadable" : "Duplicates"}
                value={stream.duplicates + stream.rejected}
                hint="Set aside, not deleted"
              />
            </div>

            <div className="flex flex-col gap-1.5">
              <div className="flex items-baseline justify-between gap-2 text-sm">
                <span className="font-medium">Next discovery run</span>
                <span className="tabular-nums text-muted-foreground">
                  {stream.queued} of {discovery.batch_size} queued
                </span>
              </div>
              <div
                className="h-2 rounded-full bg-muted"
                role="progressbar"
                aria-label="Unknown images queued for the next discovery run"
                aria-valuemin={0}
                aria-valuemax={discovery.batch_size}
                aria-valuenow={Math.min(stream.queued, discovery.batch_size)}
              >
                <div
                  className={cn("h-2 rounded-full transition-[width]", held || trouble ? "bg-amber-500" : "bg-primary")}
                  style={{ width: `${fill}%` }}
                />
              </div>
              <p className={cn("text-sm", trouble ? "text-destructive" : "text-muted-foreground")}>
                {stream.error
                  ? `Images can't be filtered: ${stream.error}`
                  : stopped && discovery.state !== "running"
                    ? "Start the stream to filter new images and run discovery on the queue."
                    : `${held ? "On hold. " : ""}${discovery.reason}.`}
              </p>
              {held && discovery.needs_names && (
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <Button size="sm" nativeButton={false} render={<Link href="/clusters" />}>
                    Name clusters
                  </Button>
                  <Button size="sm" variant="ghost" onClick={() => setConfirmRelease(true)}>
                    Continue without naming
                  </Button>
                </div>
              )}
            </div>

            <div className="flex flex-wrap justify-between gap-x-6 gap-y-1 border-t pt-3 text-xs text-muted-foreground">
              <span>
                Inbox: <span className="break-all font-mono">{stream.inbox}</span> in the project folder
                {stream.waiting > 0 && ` (${stream.waiting} waiting)`}
              </span>
              {stream.received > 0 && lastBatch && <span>{lastBatch}</span>}
            </div>
          </>
        )}
      </CardContent>

      <AlertDialog open={confirmStartOver} onOpenChange={setConfirmStartOver}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Start the stream over?</AlertDialogTitle>
            <AlertDialogDescription>
              Counts go back to zero and images you fed before are accepted again. Handled images move to
              data/stream_history and are no longer used for fine-tuning. Clusters and kept labels stay.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction disabled={startOver.isPending} onClick={() => startOver.mutate()}>
              Start over
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      <AlertDialog open={confirmRelease} onOpenChange={setConfirmRelease}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Continue without naming the clusters?</AlertDialogTitle>
            <AlertDialogDescription>
              The next batch will replace the current clusters. Those without a name will be lost and can&apos;t be used
              for fine-tuning. Labels you already named stay.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction disabled={release.isPending} onClick={() => release.mutate()}>
              Continue without naming
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </Card>
  );
}
